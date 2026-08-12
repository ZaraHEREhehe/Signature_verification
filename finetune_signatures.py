"""
Stage C, Step 3 - fine-tune the CEDAR+BHSig260-pretrained backbone on our real 526
train-split writers, locally. This is deliberately NOT a copy of the Kaggle notebook's
training loop - the data here has two constraints that change the method:

  1. Zero forgeries, anywhere (train or val). The triplet term from Step 1+2 needed a
     forged image as its negative; we have none. So this script trains ArcFace alone.
     The plan already anticipated this (section 10): "with only 2 signatures per
     person there is only ever one choice [of hardest triplet], so that part does
     nothing. We combine it with ArcFace... which gives a stable training signal at
     this data size."
  2. Exactly 2 genuine crops per writer, always. With so little raw variety,
     augmentation carries almost the entire burden of teaching the model what
     natural variation between two signings looks like - see augment() below.

Data is read straight from data/clean/ (already deskewed, trimmed and canvas-sized by
sigproc.preprocess() in B4) - no further cleaning happens here, only augmentation on
top of the clean canvas for training variety. Augmentation is NEVER applied at
enrolment/verification time - only here, during training.

Because we have no local forgeries, this script cannot measure forgery robustness.
The validation signal below (same-writer vs different-writer similarity on held-out
val-split writers) only checks that fine-tuning keeps a real writer's own two
signatures close while separating different real people - a much weaker claim than
the Step 1+2 genuine-vs-forged gap. The real forgery evaluation is Stage D's job,
once skilled forgeries exist (plan section 12) or the calibration/test groups are
used properly with the eventual production model.

Run:  python finetune_signatures.py                    (default: full run)
      python finetune_signatures.py --max-writers 20 --epochs 1   (quick smoke test)
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
CLEAN_DIR = DATA_DIR / "clean"
CHECKPOINT_IN = BASE_DIR / "checkpoint_pretrain_cedar_bhsig260.pth"
CHECKPOINT_OUT = BASE_DIR / "checkpoint_finetuned_signatures.pth"

CANVAS_W, CANVAS_H = 256, 128   # must match B4's sigproc.CANVAS_W/CANVAS_H
EMBEDDING_DIM = 512

BATCH_SIZE = 32
OVERSAMPLE = 8            # each of a writer's 2 images seen ~8x per epoch, each time
                           # with fresh random augmentation - see module docstring
LR = 2e-5                  # lower than Step 1+2's 1e-4 - fine-tuning an already-good
                           # backbone on a much smaller, narrower dataset; a high LR
                           # here risks overwriting what pretraining learned rather
                           # than adapting it
NUM_EPOCHS = 15            # starting point - time epoch 1, then decide (see Kaggle
                           # notes on this same tradeoff)
HEARTBEAT_EVERY = 20       # print progress every N batches

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model - MUST stay architecturally identical to the Kaggle notebook's EmbeddingNet,
# or the pretrained state_dict below won't load. If either changes, change both.
# ---------------------------------------------------------------------------
class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=EMBEDDING_DIM, pretrained_imagenet=False):
        super().__init__()
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_imagenet else None
        backbone = tv_models.resnet18(weights=weights)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                              stride=old_conv.stride, padding=old_conv.padding, bias=False)
        if pretrained_imagenet:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.project = nn.Linear(512, embedding_dim)

    def forward(self, x):
        return F.normalize(self.project(self.backbone(x)), p=2, dim=1)


class ArcFaceHead(nn.Module):
    """Fresh head, NOT loaded from the pretrained checkpoint - the 526 writers here
    are entirely different identities from the 315 CEDAR/BHSig260 writers, so the
    per-class weight matrix from pretraining is meaningless here. Only the backbone
    (feature extractor) transfers."""

    def __init__(self, embedding_dim, num_classes, s=30.0, m=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m

    def forward(self, embeddings, labels):
        w = F.normalize(self.weight, p=2, dim=1)
        cos = (embeddings @ w.t()).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos)
        target_logit = torch.cos(theta + self.m)
        one_hot = torch.zeros_like(cos).scatter_(1, labels.view(-1, 1), 1.0)
        return (cos * (1 - one_hot) + target_logit * one_hot) * self.s


# ---------------------------------------------------------------------------
# Image loading + augmentation - mirrors the Kaggle notebook's augment(), minus the
# canvas-fitting step (already done by B4) and adjusted for local data realities.
# ---------------------------------------------------------------------------
def load_gray(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"could not read {path}")
    return img


def to_tensor(img_u8):
    t = torch.from_numpy(img_u8.astype(np.float32) / 255.0).unsqueeze(0)
    return (t - 0.5) / 0.5


def elastic_warp(img, alpha=8.0, sigma=4.0):
    from scipy.ndimage import gaussian_filter
    h, w = img.shape
    dx = gaussian_filter(np.random.rand(h, w) * 2 - 1, sigma) * alpha
    dy = gaussian_filter(np.random.rand(h, w) * 2 - 1, sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)


def overlay_fake_mark(img):
    # our B4 data already has ruled-line remnants baked into ~40% of real crops (the
    # line-removal guard tripped that often - see Signature_verfication_plan2.md
    # section 8), so this is arguably less necessary here than for CEDAR/BHSig260,
    # but kept for consistency with the plan's stated 10% rate
    out = img.copy()
    h, w = out.shape
    pt1 = (random.randint(0, w), random.randint(0, h))
    pt2 = (random.randint(0, w), random.randint(0, h))
    color = random.randint(120, 180)
    cv2.line(out, pt1, pt2, color, random.randint(1, 2), cv2.LINE_AA)
    return out


def augment(img):
    if random.random() < 0.7:
        angle = random.uniform(-8, 8)
        h, w = img.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    if random.random() < 0.5:
        img = elastic_warp(img)
    if random.random() < 0.5:
        k = np.ones((3, 3), np.uint8)
        img = cv2.dilate(img, k, 1) if random.random() < 0.5 else cv2.erode(img, k, 1)
    if random.random() < 0.10:
        img = overlay_fake_mark(img)
    if random.random() < 0.5:
        img = np.clip(img.astype(np.float32) * random.uniform(0.9, 1.1)
                       + random.uniform(-10, 10), 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img
    # deliberately never: any flip/mirror


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_writers(split, max_writers=None):
    """signatory_id -> [crop_path, crop_path] for every writer in `split` with
    exactly the >=2 OK crops B3/B5 already guarantee. Reads straight from the
    manifest - never hardcode a writer count, recompute it (matches every other
    stage script in this repo)."""
    with open(MANIFEST_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_writer = defaultdict(list)
    for r in rows:
        if r["split"] == split and r["qc_status"] == "OK":
            by_writer[r["signatory_id"]].append(CLEAN_DIR / f"{r['crop_id']}.png")
    writers = {w: paths for w, paths in by_writer.items() if len(paths) >= 2}
    if max_writers is not None:
        keys = sorted(writers)[:max_writers]
        writers = {k: writers[k] for k in keys}
    return writers


class WriterImageDataset(Dataset):
    """(image, class_id) pairs - no anchor/positive/forged structure needed here,
    unlike Step 1+2, since there's no triplet term (see module docstring)."""

    def __init__(self, entries, train=True):
        self.entries = entries  # list of (path, label)
        self.train = train

    def __len__(self):
        return len(self.entries) * (OVERSAMPLE if self.train else 1)

    def __getitem__(self, idx):
        path, label = self.entries[idx % len(self.entries)]
        img = load_gray(path)
        if self.train:
            img = augment(img)
        return to_tensor(img), label


@torch.no_grad()
def validation_signal(model, val_writers, batch_size=64):
    """
    Embeds BOTH genuine crops of every held-out val writer in one pass (not a random
    per-epoch subsample like Step 1+2's gap metric), then compares:
      - same-writer similarity: each writer's own two crops
      - different-writer similarity: every writer's first crop against every OTHER
        writer's first crop
    Not a forgery-robustness signal - see module docstring. Returns (same, diff, gap).
    """
    model.eval()
    writers = sorted(val_writers)
    a_paths = [val_writers[w][0] for w in writers]
    b_paths = [val_writers[w][1] for w in writers]

    def embed_all(paths):
        out = []
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([to_tensor(load_gray(p)) for p in paths[i:i + batch_size]])
            out.append(model(batch.to(DEVICE)))
        return torch.cat(out)

    A, B = embed_all(a_paths), embed_all(b_paths)
    model.train()

    same = (A * B).sum(dim=1)
    sim_matrix = A @ A.t()
    n = A.shape[0]
    diff = sim_matrix[~torch.eye(n, dtype=torch.bool, device=A.device)]
    same_mean, diff_mean = same.mean().item(), diff.mean().item()
    return same_mean, diff_mean, same_mean - diff_mean


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--max-writers", type=int, default=None,
                     help="use only the first N train writers - quick smoke test")
    ap.add_argument("--checkpoint-in", default=str(CHECKPOINT_IN))
    ap.add_argument("--checkpoint-out", default=str(CHECKPOINT_OUT))
    args = ap.parse_args()

    ckpt_in = Path(args.checkpoint_in)
    if not ckpt_in.exists():
        raise SystemExit(f"Missing {ckpt_in}. Download it from Kaggle's Output tab first.")
    if not MANIFEST_CSV.exists():
        raise SystemExit(f"Missing {MANIFEST_CSV}. Run build_manifest.py first.")
    if not CLEAN_DIR.exists():
        raise SystemExit(f"Missing {CLEAN_DIR}. Run preprocess_signatures.py first.")

    print("torch:", torch.__version__, "| device:", DEVICE)

    train_writers = load_writers("train", args.max_writers)
    val_writers = load_writers("val", args.max_writers)
    print(f"train writers: {len(train_writers)}  |  val writers: {len(val_writers)}")

    class_ids = {w: i for i, w in enumerate(sorted(train_writers))}
    train_entries = [(p, class_ids[w]) for w, paths in train_writers.items() for p in paths]
    train_ds = WriterImageDataset(train_entries, train=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=0, drop_last=True)
    n_batches = len(train_loader)
    print(f"batches/epoch: {n_batches} (oversampled {OVERSAMPLE}x)")

    model = EmbeddingNet(EMBEDDING_DIM, pretrained_imagenet=False).to(DEVICE)
    ckpt = torch.load(ckpt_in, map_location=DEVICE, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    print(f"loaded pretrained backbone from {ckpt_in.name} "
          f"(pretrain epoch {ckpt.get('epoch')}, pretrain val_gap {ckpt.get('val_gap'):.3f})")

    arcface = ArcFaceHead(EMBEDDING_DIM, num_classes=len(train_writers)).to(DEVICE)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(arcface.parameters()),
                                   lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    same0, diff0, gap0 = validation_signal(model, val_writers)
    print(f"before fine-tuning: same-writer={same0:.3f} diff-writer={diff0:.3f} gap={gap0:.3f}\n")

    # Tracked separately from gap0: this gates checkpoint saving on improving DURING
    # fine-tuning, starting from -inf so epoch 1 always produces a file. Gating on
    # "beats the pretrained-only baseline" instead would mean a run where fine-tuning
    # never surpasses gap0 writes NO checkpoint at all while still printing "done" -
    # exactly the silent-failure this project has repeatedly built guards against
    # elsewhere (see B1's manifest validation, B3's qc gate, etc).
    best_gap = float("-inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            emb = model(imgs)
            logits = arcface(emb, labels)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += loss.item()
            if batch_idx % HEARTBEAT_EVERY == 0 or batch_idx == n_batches:
                print(f"  epoch {epoch:3d} batch {batch_idx:4d}/{n_batches}  "
                      f"arcface={running / batch_idx:.4f}")

        scheduler.step()
        same, diff, gap = validation_signal(model, val_writers)
        print(f"epoch {epoch:3d}/{args.epochs}  arcface={running / n_batches:.4f}  "
              f"val: same-writer={same:.3f} diff-writer={diff:.3f} gap={gap:.3f}")

        if gap > best_gap:
            best_gap = gap
            torch.save({
                "backbone_state_dict": model.state_dict(),
                "embedding_dim": EMBEDDING_DIM,
                "epoch": epoch,
                "val_gap": gap,
                "pretrained_from": str(ckpt_in.name),
                "pretrain_epoch": ckpt.get("epoch"),
            }, args.checkpoint_out)
            print(f"  saved checkpoint (best val gap so far: {gap:.3f})")

    print(f"\ndone. before fine-tuning gap: {gap0:.3f}  |  best during fine-tuning: {best_gap:.3f}")
    if best_gap < gap0:
        print(f"WARNING: fine-tuning never beat the pretrained-only baseline ({gap0:.3f}) on "
              f"this run's same/different-writer signal. The saved checkpoint is still the "
              f"best fine-tuned state seen, not necessarily better than skipping Step 3 - "
              f"worth a second look (more epochs, lower LR, or less augmentation) before "
              f"treating it as an improvement.")
    print(f"checkpoint -> {args.checkpoint_out}")


if __name__ == "__main__":
    main()
