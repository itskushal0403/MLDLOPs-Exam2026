#!/usr/bin/env python3
"""
CityScape Image Segmentation – UNet Training Script
Question 2
"""

import os, sys, json, glob, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────
# CONSTANTS  (also imported by app.py – keep at module level)
# ─────────────────────────────────────────────────────────────────────
NUM_CLASSES = 23
IMG_H       = 256
IMG_W       = 256
SAVE_DIR    = 'Question2'
NORM_MEAN   = [0.485, 0.456, 0.406]
NORM_STD    = [0.229, 0.224, 0.225]

# PIL resampling (works with Pillow 9.x and 10.x)
try:
    _BILINEAR = Image.Resampling.BILINEAR
    _NEAREST  = Image.Resampling.NEAREST
except AttributeError:           # Pillow < 9.1
    _BILINEAR = Image.BILINEAR   # type: ignore[attr-defined]
    _NEAREST  = Image.NEAREST    # type: ignore[attr-defined]

# ─────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3,
                 num_classes: int = NUM_CLASSES,
                 features=(64, 128, 256, 512)):
        super().__init__()
        self.pool  = nn.MaxPool2d(2, 2)
        self.downs = nn.ModuleList()
        self.ups   = nn.ModuleList()

        ch = in_ch
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv(f * 2, f))

        self.head = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x     = self.bottleneck(x)
        skips = list(reversed(skips))
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            s = skips[i // 2]
            if x.shape[2:] != s.shape[2:]:
                x = F.interpolate(x, size=s.shape[2:],
                                  mode='bilinear', align_corners=False)
            x = torch.cat([s, x], dim=1)
            x = self.ups[i + 1](x)
        return self.head(x)


# ─────────────────────────────────────────────────────────────────────
# MASK UTILITIES
# ─────────────────────────────────────────────────────────────────────
def _list_images(directory: str):
    exts = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(directory, e)))
    return sorted(set(files))


def detect_mask_format(mask_dir: str) -> str:
    """Return 'RGB' or 'L'."""
    sample = _list_images(mask_dir)[0]
    mode   = Image.open(sample).mode
    return 'RGB' if mode in ('RGB', 'RGBA') else 'L'


def build_color_map(mask_dir: str, n_classes: int = NUM_CLASSES,
                    sample_n: int = 200) -> dict:
    files  = _list_images(mask_dir)[:sample_n]
    counts = Counter()
    print(f"  Building color-map from {len(files)} masks …")
    for f in files:
        arr = np.array(Image.open(f).convert('RGB')).reshape(-1, 3)
        for c in np.unique(arr, axis=0):
            counts[tuple(int(v) for v in c)] += 1
    top = [col for col, _ in counts.most_common(n_classes)]
    print(f"  Found {len(top)} unique colors → mapped to {len(top)} classes")
    return {col: idx for idx, col in enumerate(top)}


def rgb_to_label(arr_rgb: np.ndarray, color_map: dict) -> np.ndarray:
    """Vectorised (R,G,B) → class-index conversion."""
    packed = (arr_rgb[:, :, 0].astype(np.int32) * 65536
            + arr_rgb[:, :, 1].astype(np.int32) * 256
            + arr_rgb[:, :, 2].astype(np.int32))
    result = np.zeros(arr_rgb.shape[:2], dtype=np.int64)
    for (r, g, b), idx in color_map.items():
        key = int(r) * 65536 + int(g) * 256 + int(b)
        result[packed == key] = idx
    return result


# ─────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────
class SegDataset(Dataset):
    def __init__(self, img_paths, mask_paths,
                 mask_fmt: str = 'L', color_map: dict = None):
        self.imgs      = img_paths
        self.masks     = mask_paths
        self.mask_fmt  = mask_fmt
        self.color_map = color_map
        self._tt       = transforms.ToTensor()
        self._norm     = transforms.Normalize(NORM_MEAN, NORM_STD)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        # ── image ─────────────────────────────────────────────
        img   = (Image.open(self.imgs[idx]).convert('RGB')
                 .resize((IMG_W, IMG_H), _BILINEAR))
        img_t = self._norm(self._tt(img))

        # ── mask ──────────────────────────────────────────────
        mask_img = (Image.open(self.masks[idx])
                    .resize((IMG_W, IMG_H), _NEAREST))

        if self.mask_fmt == 'RGB':
            arr  = np.array(mask_img.convert('RGB'))
            mask = rgb_to_label(arr, self.color_map)
        else:
            arr  = np.array(mask_img.convert('L'), dtype=np.int64)
            mask = np.clip(arr, 0, NUM_CLASSES - 1)

        return img_t, torch.tensor(mask, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────
class RunningMetrics:
    """Accumulates per-class intersection / union for mIOU & mDice."""
    def __init__(self, n: int = NUM_CLASSES):
        self.n     = n
        self.inter = np.zeros(n, dtype=np.float64)
        self.union = np.zeros(n, dtype=np.float64)
        self.ps    = np.zeros(n, dtype=np.float64)
        self.ts    = np.zeros(n, dtype=np.float64)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        p = pred.cpu().numpy().ravel()
        t = target.cpu().numpy().ravel()
        for c in range(self.n):
            pc = (p == c)
            tc = (t == c)
            self.inter[c] += (pc & tc).sum()
            self.union[c] += (pc | tc).sum()
            self.ps[c]    += pc.sum()
            self.ts[c]    += tc.sum()

    def compute(self):
        ious, dices = [], []
        for c in range(self.n):
            if self.union[c] > 0:
                ious.append(self.inter[c] / self.union[c])
            if self.ps[c] + self.ts[c] > 0:
                dices.append(2 * self.inter[c] / (self.ps[c] + self.ts[c]))
        miou  = float(np.mean(ious))  if ious  else 0.0
        mdice = float(np.mean(dices)) if dices else 0.0
        return miou, mdice


# ─────────────────────────────────────────────────────────────────────
# TRAINING / EVALUATION LOOPS
# ─────────────────────────────────────────────────────────────────────
def _train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0
    metrics    = RunningMetrics()

    for imgs, masks in tqdm(loader, desc='  train', leave=False):
        imgs  = imgs.to(device,  non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss   = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss   = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        metrics.update(logits.argmax(1).detach(), masks)

    miou, mdice = metrics.compute()
    return total_loss / len(loader), miou, mdice


@torch.no_grad()
def _eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    metrics    = RunningMetrics()

    for imgs, masks in tqdm(loader, desc='  eval ', leave=False):
        imgs  = imgs.to(device,  non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(imgs)
        loss   = criterion(logits, masks)
        total_loss += loss.item()
        metrics.update(logits.argmax(1).detach(), masks)

    miou, mdice = metrics.compute()
    return total_loss / len(loader), miou, mdice


# ─────────────────────────────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────
def _save_curve(epochs, y_tr, y_va, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, y_tr, 'b-o', ms=4, label=f'Train {ylabel}')
    ax.plot(epochs, y_va, 'r-o', ms=4, label=f'Val {ylabel}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# SAVE TEST SAMPLES (for Streamlit page 2)
# ─────────────────────────────────────────────────────────────────────
def _get_cmap():
    try:
        return plt.colormaps['tab20'].resampled(NUM_CLASSES)
    except Exception:
        return plt.cm.get_cmap('tab20', NUM_CLASSES)  # type: ignore[attr-defined]


@torch.no_grad()
def save_test_samples(model, dataset: SegDataset, n: int, save_dir: str):
    model.eval()
    device     = next(model.parameters()).device
    cmap       = _get_cmap()
    sample_dir = os.path.join(save_dir, 'samples')
    os.makedirs(sample_dir, exist_ok=True)
    info: dict = {}

    mean = np.array(NORM_MEAN)
    std  = np.array(NORM_STD)

    for i in range(min(n, len(dataset))):
        img_t, mask_t = dataset[i]
        logits = model(img_t.unsqueeze(0).to(device))
        pred   = logits.argmax(1).squeeze(0).cpu().numpy()
        gt     = mask_t.numpy()

        # Denormalise image
        img_np = img_t.permute(1, 2, 0).numpy()
        img_np = (img_np * std + mean).clip(0.0, 1.0)

        stem = os.path.splitext(os.path.basename(dataset.imgs[i]))[0]

        plt.imsave(os.path.join(sample_dir, f'img_{i}.png'),  img_np)
        plt.imsave(os.path.join(sample_dir, f'gt_{i}.png'),
                   gt,   cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1)
        plt.imsave(os.path.join(sample_dir, f'pred_{i}.png'),
                   pred, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1)

        info[stem] = {'idx':  i,
                      'img':  f'img_{i}.png',
                      'gt':   f'gt_{i}.png',
                      'pred': f'pred_{i}.png'}

    with open(os.path.join(sample_dir, 'info.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    print(f"  Saved {len(info)} test samples → '{sample_dir}'")


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
def main():
    # ── Hyper-parameters ──────────────────────────────────────────────
    BATCH_SIZE  = 16
    NUM_EPOCHS  = 20
    LR          = 3e-4
    DATA_RGB    = 'data/CameraRGB'
    DATA_MASK   = 'data/CameraMask'

    # ── Setup ─────────────────────────────────────────────────────────
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device  : {device}")
    if torch.cuda.is_available():
        print(f"GPU     : {torch.cuda.get_device_name(0)}")

    os.makedirs(SAVE_DIR,                          exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, 'plots'),   exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, 'samples'), exist_ok=True)

    # ── Data paths ────────────────────────────────────────────────────
    rgb_files  = _list_images(DATA_RGB)
    mask_files = _list_images(DATA_MASK)
    assert len(rgb_files)  > 0, f"No images in {DATA_RGB}"
    assert len(mask_files) > 0, f"No masks  in {DATA_MASK}"
    n = min(len(rgb_files), len(mask_files))
    rgb_files, mask_files = rgb_files[:n], mask_files[:n]
    print(f"Dataset : {n} image-mask pairs")

    # ── Mask format ───────────────────────────────────────────────────
    mask_fmt  = detect_mask_format(DATA_MASK)
    color_map = None
    if mask_fmt == 'RGB':
        print("Mask format: RGB  → building color-map …")
        color_map = build_color_map(DATA_MASK)
    else:
        print("Mask format: Grayscale (direct class indices)")

    # ── Split 80/20 with seed=42 ──────────────────────────────────────
    tr_imgs, te_imgs, tr_masks, te_masks = train_test_split(
        rgb_files, mask_files, test_size=0.2, random_state=42)
    print(f"Train: {len(tr_imgs)}  |  Test: {len(te_imgs)}")

    # ── Datasets & loaders ────────────────────────────────────────────
    train_ds = SegDataset(tr_imgs, tr_masks, mask_fmt, color_map)
    test_ds  = SegDataset(te_imgs, te_masks, mask_fmt, color_map)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=4,
                              pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=4,
                              pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────
    model = UNet(in_ch=3, num_classes=NUM_CLASSES).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"DataParallel: {torch.cuda.device_count()} GPUs")

    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=NUM_EPOCHS, eta_min=LR * 0.01)
    scaler    = (torch.amp.GradScaler('cuda')
                 if torch.cuda.is_available() else None)

    # ── Training loop ─────────────────────────────────────────────────
    history = {k: [] for k in
               ['tr_loss','va_loss','tr_miou','va_miou','tr_mdice','va_mdice']}
    best_miou = 0.0
    best_path = os.path.join(SAVE_DIR, 'best_model.pth')

    for ep in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_miou, tr_mdice = _train_epoch(
            model, train_loader, optimizer, criterion, scaler, device)
        va_loss, va_miou, va_mdice = _eval_epoch(
            model, test_loader,  criterion, device)
        scheduler.step()

        for key, val in zip(history,
                            [tr_loss, va_loss, tr_miou, va_miou,
                             tr_mdice, va_mdice]):
            history[key].append(val)

        print(f"Epoch {ep:02d}/{NUM_EPOCHS} | "
              f"Loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"mIOU {tr_miou:.4f}/{va_miou:.4f} | "
              f"mDice {tr_mdice:.4f}/{va_mdice:.4f}")

        # Save best model (always without DataParallel wrapper)
        core = model.module if isinstance(model, nn.DataParallel) else model
        if va_miou > best_miou:
            best_miou = va_miou
            torch.save(core.state_dict(), best_path)
            print(f"  ✓ Best saved (mIOU={best_miou:.4f})")

    # ── Reload best & final test evaluation ───────────────────────────
    core = model.module if isinstance(model, nn.DataParallel) else model
    core.load_state_dict(torch.load(best_path, map_location=device))

    _, test_miou, test_mdice = _eval_epoch(model, test_loader, criterion, device)
    print(f"\n{'═' * 54}")
    print(f"  TEST  mIOU  = {test_miou:.4f}")
    print(f"  TEST  mDice = {test_mdice:.4f}")
    print(f"{'═' * 54}\n")

    # ── Persist results ───────────────────────────────────────────────
    test_results = {'miou': round(test_miou, 4),
                    'mdice': round(test_mdice, 4)}
    with open(os.path.join(SAVE_DIR, 'test_results.json'), 'w') as fh:
        json.dump(test_results, fh, indent=2)
    with open(os.path.join(SAVE_DIR, 'training_history.json'), 'w') as fh:
        json.dump(history, fh, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────
    epochs = list(range(1, NUM_EPOCHS + 1))
    pdir   = os.path.join(SAVE_DIR, 'plots')
    _save_curve(epochs, history['tr_loss'],  history['va_loss'],
                'Loss',  'Training & Validation Loss',
                os.path.join(pdir, 'loss_curve.png'))
    _save_curve(epochs, history['tr_miou'],  history['va_miou'],
                'mIOU',  'mIOU During Training',
                os.path.join(pdir, 'miou_curve.png'))
    _save_curve(epochs, history['tr_mdice'], history['va_mdice'],
                'mDice', 'mDice During Training',
                os.path.join(pdir, 'mdice_curve.png'))
    print("Plots saved.")

    # ── Test samples for Streamlit page 2 ─────────────────────────────
    save_test_samples(model, test_ds, n=12, save_dir=SAVE_DIR)

    print(f"\n✅  All done!  Files saved in:  {SAVE_DIR}/")
    print(f"    mIOU  = {test_miou:.4f}")
    print(f"    mDice = {test_mdice:.4f}")


if __name__ == '__main__':
    main()
