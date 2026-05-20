# =============================================================================
# BRAIN TUMOR SEGMENTATION — FINAL PIPELINE
# U-Net → Centroid Prompts → MedSAM (continuing from epoch 15)
# + Optional Feature Fusion block (run if time allows)
# + Tumor Volume Calculation
#
# HOW TO SET UP ON KAGGLE:
#   1. New notebook → Settings → Accelerator → GPU T4 x2
#   2. Add your weights: + Add Data → Upload → hybrid_segmentation_v1.pth
#   3. Add BraTS data:   + Add Data → Search "BraTS2021 Task1" → Add
#   4. Run cells top to bottom
#
# EXPECTED RUNTIME:
#   Centroid fine-tuning (7 epochs): ~3-4 hours
#   Feature Fusion (if attempted):   ~2-3 hours extra
# =============================================================================


# =============================================================================
# CELL 1 — Install packages
# Run this first, then restart the kernel if Kaggle asks you to
# =============================================================================

"""
Paste and run this in your first Kaggle cell:

!pip install monai==1.3.0 nibabel scikit-image
!pip install git+https://github.com/facebookresearch/segment-anything.git

# Download the SAM ViT-B base weights from Meta (MedSAM is built on top of this)
!wget -q -O /kaggle/working/sam_vit_b.pth \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

print("Done. Restart kernel now if prompted.")
"""


# =============================================================================
# CELL 2 — Imports
# =============================================================================
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import nibabel as nib                        # reads MRI .nii.gz files
from scipy.ndimage import center_of_mass     # finds center of a blob
from skimage.transform import resize         # resizes 2D arrays
import matplotlib.pyplot as plt
import torchvision.models as tv_models
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {DEVICE}")
print(f"Number of GPUs: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.get_device_properties(i).total_memory // (1024**3)
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} — {mem}GB")


# =============================================================================
# CELL 3 — Configuration
# UPDATE the three paths below before running anything else
# =============================================================================

# ── UPDATE THESE THREE LINES ──────────────────────────────────────────────────
WEIGHTS_PATH = "/kaggle/input/YOUR-DATASET-NAME/hybrid_segmentation_v1.pth"
#               ↑ Replace YOUR-DATASET-NAME with whatever you named it on Kaggle

SAM_BASE     = "/kaggle/working/sam_vit_b.pth"
#               ↑ This gets downloaded in Cell 1, no change needed

DATA_DIR     = "/kaggle/input/brats2021-task1/BraTS2021_Training_Data"
#               ↑ Check your Kaggle Data tab for the exact folder name
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE         = 256    # all images resized to 256×256
BATCH_SIZE       = 4      # 4 images per training step, safe for 16GB VRAM
FINETUNE_EPOCHS  = 7      # adding 7 more on top of teammate's 15 = epoch 22 total
LR               = 3e-5   # LOW learning rate — model is already trained, just nudging
SEED             = 42


# =============================================================================
# CELL 4 — Load Weights from Teammate
# =============================================================================
def load_checkpoint(path):
    """
    Opens hybrid_segmentation_v1.pth and pulls out the two sets of weights.
    Your teammate saved both U-Net and MedSAM weights in one file.
    """
    ckpt = torch.load(path, map_location="cpu")

    # Print what's inside
    print(f"Checkpoint info: {ckpt.get('info', 'no description')}")
    print(f"MedSAM was trained for: {ckpt.get('medsam_epoch', '?')} epochs")
    print(f"U-Net weight tensors:   {len(ckpt['unet_state_dict'])}")
    print(f"MedSAM weight tensors:  {len(ckpt['medsam_state_dict'])}")

    return ckpt['unet_state_dict'], ckpt['medsam_state_dict']

unet_weights, medsam_weights = load_checkpoint(WEIGHTS_PATH)


# =============================================================================
# CELL 5 — Dataset
#
# BraTS MRI volumes are 3D (height × width × depth slices).
# We process them slice by slice in 2D (standard practice for memory).
# We only keep slices that actually contain tumor — no point training on
# empty slices, it just wastes time and skews the model toward predicting nothing.
#
# 80% of slices → training, 20% → validation. Same split every run (seed=42).
# =============================================================================
class BraTSDataset(Dataset):
    def __init__(self, data_dir, img_size=256, modality="flair", max_patients=None):
        """
        modality: which MRI sequence to use. "flair" shows edema best (whole tumor).
        max_patients: set to e.g. 50 for a quick test run, None for full dataset.
        """
        self.img_size = img_size
        self.samples  = []   # will store (image_path, seg_path, slice_number)
        self._build_index(data_dir, modality, max_patients)

    def _build_index(self, data_dir, modality, max_patients):
        """Walk through each patient folder, find the right files, log tumor slices."""
        patients = sorted([
            d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        ])
        if max_patients:
            patients = patients[:max_patients]

        found, skipped = 0, 0
        for p in patients:
            folder = os.path.join(data_dir, p)
            img_f = seg_f = None
            for f in os.listdir(folder):
                fl = f.lower()
                if modality in fl and fl.endswith(".nii.gz"):
                    img_f = os.path.join(folder, f)
                if "seg" in fl and fl.endswith(".nii.gz"):
                    seg_f = os.path.join(folder, f)

            if not img_f or not seg_f:
                skipped += 1
                continue

            # Load only the segmentation to check which slices have tumor
            seg_vol = nib.load(seg_f).get_fdata()
            for sl in range(seg_vol.shape[2]):
                if seg_vol[:, :, sl].max() > 0:   # any label > 0 means tumor present
                    self.samples.append((img_f, seg_f, sl))
            found += 1

        print(f"Dataset ready: {len(self.samples)} tumor slices "
              f"from {found} patients ({skipped} patients skipped)")

    @staticmethod
    def _normalize(img):
        """
        Z-score normalization then clipped and scaled to [0, 1].
        MRI images have wildly different intensity ranges across patients.
        This makes them all comparable.
        """
        mean, std = img.mean(), img.std()
        img = (img - mean) / (std + 1e-8)
        img = np.clip(img, -3, 3)          # remove extreme outliers
        img = (img + 3) / 6.0              # shift to [0, 1]
        return img.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, seg_path, sl = self.samples[idx]

        img = nib.load(img_path).get_fdata()[:, :, sl].astype(np.float32)
        seg = nib.load(seg_path).get_fdata()[:, :, sl]

        img = self._normalize(img)
        img = resize(img, (self.img_size, self.img_size),
                     preserve_range=True, anti_aliasing=True).astype(np.float32)

        # Whole Tumor = any label > 0 (combines all three tumor sub-regions)
        # This is the standard metric reported in BraTS papers
        wt = (seg > 0).astype(np.float32)
        wt = resize(wt, (self.img_size, self.img_size),
                    preserve_range=True, anti_aliasing=False)
        wt = (wt > 0.5).astype(np.float32)   # re-binarize after resize

        # Add channel dimension: [H, W] → [1, H, W] (PyTorch needs this)
        return (torch.from_numpy(img).unsqueeze(0),
                torch.from_numpy(wt).unsqueeze(0))


print("Building dataset index (this takes ~1-2 minutes)...")
full_dataset = BraTSDataset(DATA_DIR, img_size=IMG_SIZE)

# Reproducible 80/20 split
n_train = int(0.8 * len(full_dataset))
n_val   = len(full_dataset) - n_train
train_ds, val_ds = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)
print(f"Train: {len(train_ds)} slices | Val: {len(val_ds)} slices")


# =============================================================================
# CELL 6 — U-Net Model
#
# Your teammate used a U-Net with a ResNet-34 encoder.
# ResNet-34 is a standard image classification network that we use as the
# "downsampling" part of U-Net. We confirmed this from the weight file —
# the keys are named encoder.layer1, encoder.layer2, etc.
#
# We load the weights with strict=False, which means "load what matches,
# ignore what doesn't" — handles small differences without crashing.
# =============================================================================
class ResNetUNet(nn.Module):
    """
    U-Net using ResNet-34 as encoder backbone.
    Encoder compresses the image, decoder reconstructs a segmentation mask.
    Skip connections pass encoder features directly to decoder — this is the
    key U-Net idea that preserves spatial detail.
    """
    def __init__(self):
        super().__init__()
        # Load ResNet-34 without pretrained ImageNet weights (we'll load BraTS weights)
        backbone = tv_models.resnet34(pretrained=False)

        # Modify first layer: ResNet expects 3 colour channels, MRI has 1
        self.encoder_conv1  = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder_bn1    = backbone.bn1
        self.encoder_relu   = backbone.relu
        self.encoder_pool   = backbone.maxpool
        self.encoder_layer1 = backbone.layer1   # output: 64 channels,  H/4
        self.encoder_layer2 = backbone.layer2   # output: 128 channels, H/8
        self.encoder_layer3 = backbone.layer3   # output: 256 channels, H/16
        self.encoder_layer4 = backbone.layer4   # output: 512 channels, H/32

        # Decoder: each block doubles spatial size, halves channels
        # The +skip means we concatenate encoder features (skip connection)
        self.up4    = self._decoder_block(512, 256)
        self.up3    = self._decoder_block(256 + 256, 128)   # 256 from up4 + 256 skip from e3
        self.up2    = self._decoder_block(128 + 128, 64)
        self.up1    = self._decoder_block(64  + 64,  64)
        self.up0    = self._decoder_block(64  + 64,  32)
        self.output = nn.Conv2d(32, 1, kernel_size=1)       # final 1-channel mask

    @staticmethod
    def _decoder_block(in_ch, out_ch):
        """Upsample → BN → ReLU → Conv → BN → ReLU"""
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Encode (compress)
        e0 = self.encoder_relu(self.encoder_bn1(self.encoder_conv1(x)))
        ep = self.encoder_pool(e0)
        e1 = self.encoder_layer1(ep)
        e2 = self.encoder_layer2(e1)
        e3 = self.encoder_layer3(e2)
        e4 = self.encoder_layer4(e3)

        # Decode (expand) with skip connections
        d4 = self.up4(e4)
        d3 = self.up3(torch.cat([d4, e3], dim=1))   # torch.cat joins along channel axis
        d2 = self.up2(torch.cat([d3, e2], dim=1))
        d1 = self.up1(torch.cat([d2, e1], dim=1))
        d0 = self.up0(torch.cat([d1, e0], dim=1))
        return self.output(d0)                        # raw logits, not probabilities


unet = ResNetUNet().to(DEVICE)
missing, unexpected = unet.load_state_dict(unet_weights, strict=False)
print(f"U-Net loaded — missing: {len(missing)} keys, unexpected: {len(unexpected)} keys")
if missing:
    print(f"  First few missing: {missing[:3]}")
unet.eval()   # eval mode: disables dropout, fixes batch norm stats


# =============================================================================
# CELL 7 — Centroid Prompt Generator
#
# Previously your pipeline used bounding boxes as prompts for MedSAM.
# Problem: a loose box includes a lot of background, confusing the decoder.
#
# We switch to centroid point prompts:
#   - Find the center of mass of U-Net's predicted tumor blob
#   - Give MedSAM one foreground point: "the tumor is approximately here"
#   - MedSAM's decoder then figures out the exact boundary
#
# This is cleaner signal, less noise, and matches how MedSAM was designed to work.
# =============================================================================
def get_centroid_prompt(binary_mask):
    """
    Given a 2D binary mask (numpy array, H×W), find the tumor centroid.

    Returns:
      points: shape [1, 2] — (x, y) pixel coordinate of centroid
      labels: shape [1]    — value 1 means "foreground point" to MedSAM
    """
    h, w = binary_mask.shape

    if binary_mask.max() == 0:
        # U-Net found nothing — point to image center, label as background (0)
        # MedSAM will likely predict empty mask, which is correct
        return np.array([[w//2, h//2]], dtype=np.float32), np.array([0], dtype=np.int32)

    cy, cx = center_of_mass(binary_mask)
    cy, cx = int(round(cy)), int(round(cx))
    cy = np.clip(cy, 0, h - 1)
    cx = np.clip(cx, 0, w - 1)

    # MedSAM expects (x, y) order — note: x=column, y=row
    return np.array([[cx, cy]], dtype=np.float32), np.array([1], dtype=np.int32)


def batch_centroids(binary_masks_np):
    """
    Run get_centroid_prompt for a whole batch.
    binary_masks_np: [B, H, W] numpy
    Returns: points [B, 1, 2], labels [B, 1]
    """
    pts, lbls = [], []
    for mask in binary_masks_np:
        p, l = get_centroid_prompt(mask)
        pts.append(p[np.newaxis])    # [1,2] → [1,1,2]
        lbls.append(l[np.newaxis])   # [1]   → [1,1]
    return np.stack(pts), np.stack(lbls)   # [B,1,2], [B,1]


# =============================================================================
# CELL 8 — MedSAM Setup
#
# MedSAM is SAM (Meta's Segment Anything Model) fine-tuned for medical images.
# Architecture: ViT-B image encoder → prompt encoder → mask decoder
#
# We load Meta's base SAM weights first, then overwrite with your teammate's
# fine-tuned weights. This means the decoder already "knows" BraTS from epoch 15.
#
# We freeze the image encoder (it's huge — 86M params — and already good).
# We only train the mask decoder and prompt encoder (~4M params total).
# This is what makes it feasible on a single T4 in a few hours.
# =============================================================================
from segment_anything import sam_model_registry

medsam = sam_model_registry["vit_b"](checkpoint=SAM_BASE)
medsam = medsam.to(DEVICE)

# Load your teammate's fine-tuned weights on top of base SAM
missing, unexpected = medsam.load_state_dict(medsam_weights, strict=False)
print(f"MedSAM loaded — missing: {len(missing)}, unexpected: {len(unexpected)}")

# Freeze image encoder — too expensive, already good
for p in medsam.image_encoder.parameters():
    p.requires_grad = False

# Unfreeze decoder and prompt encoder — this is what we train
for p in medsam.mask_decoder.parameters():
    p.requires_grad = True
for p in medsam.prompt_encoder.parameters():
    p.requires_grad = True

trainable = sum(p.numel() for p in medsam.parameters() if p.requires_grad)
total     = sum(p.numel() for p in medsam.parameters())
print(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)")


# =============================================================================
# CELL 9 — MedSAM Forward Pass
# =============================================================================
def medsam_forward(medsam, imgs_np, points_np, labels_np):
    """
    Run one forward pass of MedSAM with centroid prompts.

    Args:
      imgs_np:   numpy [B, H, W], values in [0,1]
      points_np: numpy [B, 1, 2], centroid (x,y) coords
      labels_np: numpy [B, 1],    1=foreground, 0=background

    Returns:
      pred_masks: tensor [B, 1, H, W], raw logits (not sigmoid yet)
    """
    B, H, W = imgs_np.shape

    # MedSAM's image encoder expects RGB at 1024×1024
    # We have grayscale MRI, so we repeat the channel 3 times (R=G=B=MRI)
    imgs_rgb  = np.stack([imgs_np]*3, axis=1)                   # [B, 3, H, W]
    imgs_1024 = F.interpolate(
        torch.from_numpy(imgs_rgb).float(),
        size=(1024, 1024), mode='bilinear', align_corners=False
    ).to(DEVICE)

    # Scale point coordinates from 256 → 1024 (since we resized the image)
    pts_scaled = points_np * (1024.0 / H)

    # Image encoder is frozen — no gradient needed here
    with torch.no_grad():
        img_emb = medsam.image_encoder(imgs_1024)   # [B, 256, 64, 64]

    # Convert prompts to tensors
    pts_t  = torch.from_numpy(pts_scaled).float().to(DEVICE)    # [B, 1, 2]
    lbls_t = torch.from_numpy(labels_np).int().to(DEVICE)       # [B, 1]

    # Encode prompts into embeddings MedSAM's decoder understands
    sparse_emb, dense_emb = medsam.prompt_encoder(
        points=(pts_t, lbls_t), boxes=None, masks=None
    )

    # Decode into mask
    low_res, _ = medsam.mask_decoder(
        image_embeddings=img_emb,
        image_pe=medsam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,    # give us the single best mask
    )   # [B, 1, 256, 256]

    # Upsample from 256×256 back to our working resolution
    pred = F.interpolate(low_res, size=(H, W), mode='bilinear', align_corners=False)
    return pred   # [B, 1, H, W] — still logits, apply sigmoid for probabilities


# =============================================================================
# CELL 10 — Training
#
# Loss = 50% Dice loss + 50% BCE loss
# Dice loss directly optimises the Dice score you report in the paper.
# BCE loss stabilises training, especially for small tumors.
#
# Mixed precision (autocast) halves VRAM usage with no quality loss.
# =============================================================================
from monai.losses import DiceLoss

optimizer  = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, medsam.parameters()),
    lr=LR, weight_decay=1e-4
)
# Cosine schedule: LR starts at LR, smoothly decays to near-zero by last epoch
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=FINETUNE_EPOCHS, eta_min=1e-7
)
dice_loss_fn = DiceLoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5)
bce_loss_fn  = nn.BCEWithLogitsLoss()
scaler       = torch.cuda.amp.GradScaler()   # manages mixed precision scaling

history = {"train_loss": [], "val_dice": [], "val_loss": []}
best_dice = 0.0


def compute_dice(pred_logits, gt_mask):
    """
    Compute Dice score for a batch.
    pred_logits: raw model output (before sigmoid)
    gt_mask:     ground truth binary mask
    Returns mean Dice across the batch.
    """
    pred_bin = (torch.sigmoid(pred_logits) > 0.5).float()
    inter    = (pred_bin * gt_mask).sum(dim=(2, 3))
    union    = pred_bin.sum(dim=(2, 3)) + gt_mask.sum(dim=(2, 3))
    dice     = ((2 * inter + 1e-5) / (union + 1e-5))
    return dice.mean().item()


def run_one_epoch(loader, train_mode):
    medsam.train(train_mode)
    total_loss, total_dice, steps = 0.0, 0.0, 0

    for imgs, masks in loader:
        imgs_np = imgs.squeeze(1).numpy()   # [B, H, W] numpy for centroid calc
        masks   = masks.to(DEVICE)

        # Step 1: U-Net predicts rough tumor location (no gradient — U-Net is frozen)
        with torch.no_grad():
            unet_pred  = torch.sigmoid(unet(imgs.to(DEVICE)))
            unet_bin   = (unet_pred > 0.5).squeeze(1).cpu().numpy()   # [B, H, W]

        # Step 2: Convert U-Net output to centroid prompts
        pts_np, lbls_np = batch_centroids(unet_bin)

        # Step 3: MedSAM forward pass + loss
        if train_mode:
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                pred = medsam_forward(medsam, imgs_np, pts_np, lbls_np)
                loss = (0.5 * dice_loss_fn(pred, masks) +
                        0.5 * bce_loss_fn(pred, masks))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad(), torch.cuda.amp.autocast():
                pred = medsam_forward(medsam, imgs_np, pts_np, lbls_np)
                loss = (0.5 * dice_loss_fn(pred, masks) +
                        0.5 * bce_loss_fn(pred, masks))

        total_loss += loss.item()
        total_dice += compute_dice(pred, masks)
        steps      += 1

    return total_loss / steps, total_dice / steps


print(f"Fine-tuning MedSAM for {FINETUNE_EPOCHS} epochs (continuing from epoch 15)...\n")

for epoch in range(1, FINETUNE_EPOCHS + 1):
    tr_loss, _        = run_one_epoch(train_loader, train_mode=True)
    val_loss, val_dice = run_one_epoch(val_loader,  train_mode=False)
    scheduler.step()

    history["train_loss"].append(tr_loss)
    history["val_loss"].append(val_loss)
    history["val_dice"].append(val_dice)

    tag = ""
    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(medsam.state_dict(), "/kaggle/working/medsam_best.pth")
        tag = "  ← best saved"

    print(f"Epoch {epoch:02d}/{FINETUNE_EPOCHS}  "
          f"(global ~{15+epoch:02d})  |  "
          f"Train Loss: {tr_loss:.4f}  |  "
          f"Val Loss: {val_loss:.4f}  |  "
          f"Val Dice: {val_dice:.4f}{tag}")

print(f"\nBest Val Dice: {best_dice:.4f}")


# =============================================================================
# CELL 11 — Final Evaluation
# Reports U-Net Dice vs Hybrid Dice for the paper
# =============================================================================
# Load best checkpoint
medsam.load_state_dict(torch.load("/kaggle/working/medsam_best.pth"))
medsam.eval()
unet.eval()

unet_scores, hybrid_scores = [], []

for imgs, masks in val_loader:
    imgs_np = imgs.squeeze(1).numpy()
    masks   = masks.to(DEVICE)

    with torch.no_grad():
        # U-Net prediction
        unet_pred = torch.sigmoid(unet(imgs.to(DEVICE)))
        unet_bin  = (unet_pred > 0.5).float()

        # Centroid from U-Net → MedSAM
        unet_np  = unet_bin.squeeze(1).cpu().numpy()
        pts, lbl = batch_centroids(unet_np)
        with torch.cuda.amp.autocast():
            hybrid_pred = medsam_forward(medsam, imgs_np, pts, lbl)
        hybrid_bin = (torch.sigmoid(hybrid_pred) > 0.5).float()

    # Per-sample Dice
    for b in range(masks.shape[0]):
        gt = masks[b]

        u_i  = (unet_bin[b]   * gt).sum()
        u_u  = unet_bin[b].sum()   + gt.sum()
        unet_scores.append(((2*u_i + 1e-5)/(u_u + 1e-5)).item())

        h_i  = (hybrid_bin[b] * gt).sum()
        h_u  = hybrid_bin[b].sum()  + gt.sum()
        hybrid_scores.append(((2*h_i + 1e-5)/(h_u + 1e-5)).item())

unet_arr   = np.array(unet_scores)
hybrid_arr = np.array(hybrid_scores)

print("\n" + "="*58)
print("       RESULTS — WHOLE TUMOR DICE (VALIDATION SET)")
print("="*58)
print(f"  U-Net alone:           {unet_arr.mean():.4f}  ±  {unet_arr.std():.4f}")
print(f"  Hybrid (U-Net+MedSAM): {hybrid_arr.mean():.4f}  ±  {hybrid_arr.std():.4f}")
delta = (hybrid_arr.mean() - unet_arr.mean()) * 100
print(f"  Change:                {delta:+.2f} percentage points")
print("="*58)

np.save("/kaggle/working/unet_dice.npy",   unet_arr)
np.save("/kaggle/working/hybrid_dice.npy", hybrid_arr)


# =============================================================================
# CELL 12 — Tumor Volume Calculation
#
# For the medical application section of the paper.
# Works on the full 3D volume of a patient (not slice by slice).
# BraTS uses 1mm isotropic voxels, so 1 voxel = 1mm³.
# Volume in mL = total voxels / 1000 (since 1mL = 1000mm³)
# =============================================================================
def segment_patient_3d(patient_dir, unet, medsam, device, img_size=256):
    """
    Run the full U-Net → MedSAM pipeline on all slices of one patient.
    Reconstructs a 3D segmentation mask and computes tumor volume.

    Returns:
      volume_ml:  float  — tumor volume in millilitres
      seg_3d:     numpy  — [H, W, D] binary segmentation mask
      spacing_mm: tuple  — (dx, dy, dz) voxel size in mm
    """
    # Find image and segmentation files
    img_f = seg_f = None
    for f in os.listdir(patient_dir):
        fl = f.lower()
        if "flair" in fl and fl.endswith(".nii.gz"):
            img_f = os.path.join(patient_dir, f)
        if "seg" in fl and fl.endswith(".nii.gz"):
            seg_f = os.path.join(patient_dir, f)

    nii      = nib.load(img_f)
    img_vol  = nii.get_fdata().astype(np.float32)   # [H, W, D]

    # Get real voxel size from the NIfTI header (BraTS is 1mm isotropic)
    try:
        spacing_mm = tuple(float(z) for z in nii.header.get_zooms()[:3])
    except:
        spacing_mm = (1.0, 1.0, 1.0)

    H, W, D = img_vol.shape
    seg_3d  = np.zeros((H, W, D), dtype=np.float32)

    unet.eval(); medsam.eval()

    for sl in range(D):
        sl_img = img_vol[:, :, sl]

        # Normalise
        m, s   = sl_img.mean(), sl_img.std()
        sl_img = np.clip((sl_img - m) / (s + 1e-8), -3, 3)
        sl_img = ((sl_img + 3) / 6.0).astype(np.float32)

        # Resize to model input size
        sl_rs  = resize(sl_img, (img_size, img_size),
                        preserve_range=True, anti_aliasing=True).astype(np.float32)

        img_t  = torch.from_numpy(sl_rs).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            unet_pred = torch.sigmoid(unet(img_t))
        unet_bin = (unet_pred > 0.5).squeeze().cpu().numpy()

        # Skip if U-Net sees nothing (avoids false positives on empty slices)
        if unet_bin.sum() < 5:
            continue

        pts, lbls = batch_centroids(unet_bin[np.newaxis])

        with torch.no_grad(), torch.cuda.amp.autocast():
            pred = medsam_forward(medsam, sl_rs[np.newaxis], pts, lbls)
        msam_bin = (torch.sigmoid(pred) > 0.5).squeeze().cpu().numpy()

        # Resize mask back to original slice resolution
        msam_orig = resize(msam_bin.astype(np.float32), (H, W),
                           preserve_range=True, anti_aliasing=False)
        seg_3d[:, :, sl] = (msam_orig > 0.5).astype(np.float32)

    # Volume: count voxels × volume per voxel
    voxel_vol_mm3 = float(np.prod(spacing_mm))
    n_voxels      = int(seg_3d.sum())
    volume_ml     = (n_voxels * voxel_vol_mm3) / 1000.0   # mm³ → mL

    return volume_ml, seg_3d, spacing_mm


# Run on first 3 patients as demonstration
patient_dirs = sorted([
    os.path.join(DATA_DIR, d)
    for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])[:3]

print("\nTumor Volume Estimation")
print("-" * 45)
for pdir in patient_dirs:
    vol, _, spacing = segment_patient_3d(pdir, unet, medsam, DEVICE)
    name = os.path.basename(pdir)
    print(f"  {name}: {vol:.1f} mL  (spacing: {spacing})")
print("\n  Reference: typical GBM volume at diagnosis = 20–40 mL")


# =============================================================================
# CELL 13 — Visualisation (paper figures)
# 4 columns: Input | Ground Truth | U-Net | Hybrid
# =============================================================================
def make_figure(n=5, save_path="/kaggle/working/segmentation_results.png"):
    unet.eval(); medsam.eval()
    indices = np.random.RandomState(0).choice(len(val_ds), n, replace=False)

    fig, axes = plt.subplots(n, 4, figsize=(16, 4*n))
    fig.suptitle("Brain Tumor Segmentation — Qualitative Results", fontsize=14)

    for ax, title in zip(axes[0],
                         ["Input (FLAIR)", "Ground Truth", "U-Net", "Hybrid (Ours)"]):
        ax.set_title(title, fontsize=11, fontweight='bold')

    for row, idx in enumerate(indices):
        img_t, mask_t = val_ds[idx]
        img_np  = img_t.squeeze().numpy()
        mask_np = mask_t.squeeze().numpy()

        with torch.no_grad():
            up   = torch.sigmoid(unet(img_t.unsqueeze(0).to(DEVICE)))
        ubin = (up > 0.5).squeeze().cpu().numpy()

        pts, lbls = batch_centroids(ubin[np.newaxis])
        with torch.no_grad(), torch.cuda.amp.autocast():
            hp = medsam_forward(medsam, img_np[np.newaxis], pts, lbls)
        hbin = (torch.sigmoid(hp) > 0.5).squeeze().cpu().numpy()

        def dice(p, g):
            return (2*(p*g).sum()+1e-5) / (p.sum()+g.sum()+1e-5)

        for col, (overlay, cmap, subtitle) in enumerate([
            (None,    None,      ""),
            (mask_np, "Reds",    ""),
            (ubin,    "Blues",   f"Dice: {dice(ubin,  mask_np):.3f}"),
            (hbin,    "Greens",  f"Dice: {dice(hbin,  mask_np):.3f}"),
        ]):
            ax = axes[row, col]
            ax.imshow(img_np, cmap="gray")
            if overlay is not None:
                ax.imshow(overlay, cmap=cmap, alpha=0.45, vmin=0, vmax=1)
            ax.axis("off")
            if subtitle:
                ax.set_xlabel(subtitle, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")

make_figure()


# =============================================================================
# CELL 14 — Training Curves
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

epochs = range(1, len(history["train_loss"]) + 1)
ax1.plot(epochs, history["train_loss"], 'b-o', label="Train Loss")
ax1.plot(epochs, history["val_loss"],   'r-o', label="Val Loss")
ax1.set(xlabel="Epoch (relative)", ylabel="Loss", title="Loss Curve")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epochs, history["val_dice"], 'g-o', linewidth=2, label="Hybrid Val Dice")
ax2.axhline(unet_arr.mean(), color='b', ls='--', label=f"U-Net baseline ({unet_arr.mean():.3f})")
ax2.set(xlabel="Epoch (relative)", ylabel="Dice", title="Validation Dice")
ax2.set_ylim([0.6, 1.0]); ax2.legend(); ax2.grid(alpha=0.3)

plt.suptitle("Fine-tuning Progress (continuing from epoch 15)", fontsize=12)
plt.tight_layout()
plt.savefig("/kaggle/working/training_curves.png", dpi=150)
plt.show()


# =============================================================================
# CELL 15 — Save summary for paper
# =============================================================================
summary = {
    "unet_dice":          float(unet_arr.mean()),
    "unet_dice_std":      float(unet_arr.std()),
    "hybrid_dice":        float(hybrid_arr.mean()),
    "hybrid_dice_std":    float(hybrid_arr.std()),
    "improvement_pp":     float(delta),
    "n_val_slices":       len(unet_arr),
    "medsam_epochs_total": 15 + FINETUNE_EPOCHS,
    "prompt_type":        "centroid_point",
}
with open("/kaggle/working/results.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== FILES TO DOWNLOAD FROM KAGGLE OUTPUT TAB ===")
print("  medsam_best.pth           — best model weights")
print("  unet_dice.npy             — per-sample U-Net scores")
print("  hybrid_dice.npy           — per-sample hybrid scores")
print("  results.json              — numbers for the paper")
print("  segmentation_results.png  — qualitative figure")
print("  training_curves.png       — training curve figure")


# =============================================================================
# =============================================================================
# OPTIONAL — FEATURE FUSION BLOCK
# Only run this if centroid pipeline is done AND you have time left.
# Adds ~2-3 hours of training.
#
# What is feature fusion?
# Instead of U-Net giving MedSAM just a point prompt (one number),
# we take the internal feature map from U-Net's bottleneck (a rich
# 512-channel spatial representation of the tumor) and inject it
# directly into MedSAM's decoder as an additional input.
#
# Think of it like this:
#   Centroid:       "The tumor is roughly at pixel (120, 140)"
#   Feature Fusion: "Here is a detailed anatomical map of where the
#                    tumor is and what it looks like — use this too"
#
# This is the thing the other AI recommended. It's a good idea.
# We just wanted centroid working first as a safe baseline.
# =============================================================================

# =============================================================================
# FUSION CELL 1 — Fusion Module Definition
# =============================================================================
class UNetFeatureExtractor(nn.Module):
    """
    Runs the U-Net encoder and returns the bottleneck feature map.
    This is the deepest, most semantically rich representation U-Net makes.
    Shape: [B, 512, H/32, W/32] — e.g. for 256×256 input: [B, 512, 8, 8]
    We don't run the decoder, just grab the bottleneck.
    """
    def __init__(self, unet_model):
        super().__init__()
        # Reference the same encoder layers — no copying, no extra memory
        self.enc_conv1  = unet_model.encoder_conv1
        self.enc_bn1    = unet_model.encoder_bn1
        self.enc_relu   = unet_model.encoder_relu
        self.enc_pool   = unet_model.encoder_pool
        self.layer1     = unet_model.encoder_layer1
        self.layer2     = unet_model.encoder_layer2
        self.layer3     = unet_model.encoder_layer3
        self.layer4     = unet_model.encoder_layer4

    def forward(self, x):
        x = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))
        x = self.enc_pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x   # [B, 512, H/32, W/32]


class FusionAdapter(nn.Module):
    """
    Converts U-Net's bottleneck feature map into a format MedSAM's decoder
    can accept as an additional "dense prompt" (spatial embedding).

    U-Net bottleneck:      [B, 512, 8, 8]
    MedSAM dense prompt:   [B, 256, 64, 64]   ← what we need to produce

    We do this with:
      1. A 1×1 conv to change 512 channels → 256 channels
      2. Bilinear upsample from 8×8 → 64×64
      3. Layer norm to stabilise the values
    """
    def __init__(self, unet_channels=512, medsam_embed_dim=256):
        super().__init__()
        self.channel_proj = nn.Conv2d(unet_channels, medsam_embed_dim, kernel_size=1)
        self.norm         = nn.LayerNorm(medsam_embed_dim)

    def forward(self, unet_features):
        # unet_features: [B, 512, 8, 8]
        x = self.channel_proj(unet_features)          # [B, 256, 8, 8]
        x = F.interpolate(x, size=(64, 64),
                          mode='bilinear', align_corners=False)   # [B, 256, 64, 64]
        # LayerNorm expects channel-last: [B, H, W, C]
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)                    # back to [B, 256, 64, 64]
        return x


# Instantiate
unet_extractor = UNetFeatureExtractor(unet).to(DEVICE)
fusion_adapter  = FusionAdapter(512, 256).to(DEVICE)

# =============================================================================
# FUSION CELL 2 — Fusion Forward Pass
# =============================================================================
def medsam_fusion_forward(medsam, unet_extractor, fusion_adapter,
                           imgs_np, points_np, labels_np):
    """
    Like medsam_forward, but also injects U-Net features as dense prompt.

    The key difference from standard MedSAM:
      Standard:  dense_prompt = zeros (MedSAM's default when no mask given)
      Fusion:    dense_prompt = U-Net bottleneck features (via adapter)

    This gives the decoder spatial context that point prompts alone can't provide.
    """
    B, H, W = imgs_np.shape

    imgs_rgb  = np.stack([imgs_np]*3, axis=1)
    imgs_1024 = F.interpolate(
        torch.from_numpy(imgs_rgb).float(),
        size=(1024, 1024), mode='bilinear', align_corners=False
    ).to(DEVICE)

    imgs_256  = torch.from_numpy(
        np.stack([imgs_np]*3, axis=1)
    ).float().to(DEVICE)   # [B, 3, H, W] — for U-Net extractor

    # Get U-Net bottleneck features
    unet_input = torch.from_numpy(imgs_np).float().unsqueeze(1).to(DEVICE)  # [B,1,H,W]
    with torch.no_grad():
        unet_feat = unet_extractor(unet_input)       # [B, 512, 8, 8]
    dense_extra = fusion_adapter(unet_feat)           # [B, 256, 64, 64]

    pts_scaled = points_np * (1024.0 / H)

    with torch.no_grad():
        img_emb = medsam.image_encoder(imgs_1024)    # [B, 256, 64, 64]

    pts_t  = torch.from_numpy(pts_scaled).float().to(DEVICE)
    lbls_t = torch.from_numpy(labels_np).int().to(DEVICE)

    sparse_emb, dense_emb = medsam.prompt_encoder(
        points=(pts_t, lbls_t), boxes=None, masks=None
    )

    # Add U-Net features to MedSAM's dense prompt
    # This is the fusion: both "what SAM sees" + "what U-Net sees"
    dense_emb_fused = dense_emb + dense_extra

    low_res, _ = medsam.mask_decoder(
        image_embeddings=img_emb,
        image_pe=medsam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb_fused,   # ← fused, not plain
        multimask_output=False,
    )

    pred = F.interpolate(low_res, size=(H, W), mode='bilinear', align_corners=False)
    return pred


# =============================================================================
# FUSION CELL 3 — Train the Fusion Adapter
# Only the adapter gets trained (small, fast). MedSAM decoder stays as-is.
# =============================================================================
FUSION_EPOCHS = 5
FUSION_LR     = 1e-4   # higher than fine-tuning since adapter starts from scratch

# Freeze everything except the adapter
for p in medsam.parameters():
    p.requires_grad = False
for p in fusion_adapter.parameters():
    p.requires_grad = True

fusion_opt = torch.optim.AdamW(fusion_adapter.parameters(),
                                lr=FUSION_LR, weight_decay=1e-4)
fusion_scaler = torch.cuda.amp.GradScaler()

best_fusion_dice = 0.0
print(f"Training Fusion Adapter for {FUSION_EPOCHS} epochs...\n")

for epoch in range(1, FUSION_EPOCHS + 1):
    fusion_adapter.train()
    tr_loss, tr_steps = 0.0, 0

    for imgs, masks in train_loader:
        imgs_np = imgs.squeeze(1).numpy()
        masks   = masks.to(DEVICE)

        with torch.no_grad():
            unet_pred = (torch.sigmoid(unet(imgs.to(DEVICE))) > 0.5).squeeze(1).cpu().numpy()
        pts_np, lbls_np = batch_centroids(unet_pred)

        fusion_opt.zero_grad()
        with torch.cuda.amp.autocast():
            pred = medsam_fusion_forward(
                medsam, unet_extractor, fusion_adapter,
                imgs_np, pts_np, lbls_np
            )
            loss = (0.5 * dice_loss_fn(pred, masks) +
                    0.5 * bce_loss_fn(pred, masks))
        fusion_scaler.scale(loss).backward()
        fusion_opt.step()
        fusion_scaler.update()
        tr_loss += loss.item(); tr_steps += 1

    # Validation
    fusion_adapter.eval()
    val_dice_f, val_steps = 0.0, 0
    for imgs, masks in val_loader:
        imgs_np = imgs.squeeze(1).numpy()
        masks   = masks.to(DEVICE)
        with torch.no_grad():
            unet_bin = (torch.sigmoid(unet(imgs.to(DEVICE))) > 0.5).squeeze(1).cpu().numpy()
        pts_np, lbls_np = batch_centroids(unet_bin)
        with torch.no_grad(), torch.cuda.amp.autocast():
            pred = medsam_fusion_forward(
                medsam, unet_extractor, fusion_adapter,
                imgs_np, pts_np, lbls_np
            )
        val_dice_f += compute_dice(pred, masks); val_steps += 1

    vd = val_dice_f / val_steps
    tag = ""
    if vd > best_fusion_dice:
        best_fusion_dice = vd
        torch.save({
            "medsam": medsam.state_dict(),
            "adapter": fusion_adapter.state_dict(),
        }, "/kaggle/working/fusion_best.pth")
        tag = "  ← best saved"

    print(f"Fusion Epoch {epoch}/{FUSION_EPOCHS}  |  "
          f"Train Loss: {tr_loss/tr_steps:.4f}  |  "
          f"Val Dice: {vd:.4f}{tag}")

print(f"\nFusion Best Dice: {best_fusion_dice:.4f}")
print(f"Centroid Best Dice: {best_dice:.4f}")
print(f"U-Net Baseline:    {unet_arr.mean():.4f}")
