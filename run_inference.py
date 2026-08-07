"""
Stage B0 — Signature detection, cropping and provenance capture.

Replaces the original crop script. Differences that matter:
  * Mapping is keyed on the source file's path RELATIVE TO THE ARCHIVE ROOT, not on
    its bare filename. Repeated filenames across subfolders no longer overwrite each other.
  * Crops are saved as PNG in COLOUR. PNG because JPEG's DCT ringing on thin strokes is
    card-specific noise a metric-learning model will learn as identity. Colour because
    Stage B4 removes bank stamps in HSV, which is impossible after grayscale conversion.
  * Crop IDs are deterministic: {card_id}_c00, _c01 ... ordered by position on the card
    (top-to-bottom, then left-to-right). Re-running reproduces identical IDs, so manual
    joint-account labels and QC decisions survive a re-crop.
  * Every detection's raw bbox and confidence are recorded, so padding can be changed
    later without re-running detection, and duplicate boxes can be audited.
  * card_id is a keyed hash of the account number. The account number never appears in a
    crop filename or in any file outside secret/.
  * Nothing fails silently. Degenerate boxes, unreadable images and save errors are all
    recorded with a status.

Outputs:
    data/crops/<card_id>_cNN.png      colour crops
    data/detections.csv               one row per crop  -> feeds B1 manifest
    data/cards.csv                    one row per source card, including empty ones
    secret/card_lookup.csv            card_id -> real account / path   (never commit)
    secret/card_id_secret.txt         HMAC key                          (never commit)

Run:  python run_inference.py
"""

import csv
import hashlib
import hmac
import os
import secrets
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

# ---- CONFIG ----
BASE_DIR = Path(__file__).parent
ZIP_PATH = BASE_DIR / "SS Card Sample Data.zip"
# The extracted archive is currently "SS Card Sample Data" (spaces). Accept either name.
EXTRACT_DIR = next(
    (p for p in (BASE_DIR / "SS Card Sample Data", BASE_DIR / "SS_Card_Sample_Data") if p.exists()),
    BASE_DIR / "SS_Card_Sample_Data",
)
CHECKPOINT_PATH = BASE_DIR / "checkpoint_best_total.pth"

DATA_DIR = BASE_DIR / "data"
CROP_DIR = DATA_DIR / "crops"
DETECTIONS_CSV = DATA_DIR / "detections.csv"
CARDS_CSV = DATA_DIR / "cards.csv"

SECRET_DIR = BASE_DIR / "secret"
LOOKUP_CSV = SECRET_DIR / "card_lookup.csv"
SECRET_FILE = SECRET_DIR / "card_id_secret.txt"

THRESHOLD = 0.5        # detector confidence. Try 0.3 to recover cards that detect nothing.
PAD_FRAC = 0.06        # padding as a fraction of box size, per axis
PAD_MIN_PX = 4
DEDUPE_IOU = 0.6       # boxes overlapping more than this are the same signature; keep higher conf
ROW_TOL = 0.6          # two boxes are on the same row if their y-centres differ by < this * height
CROP_VERSION = "crop-v2.0"
DEVICE = os.environ.get("SIGVER_DEVICE", "cpu")


# ---- card_id hashing ----
def load_or_create_secret() -> bytes:
    """
    HMAC key for card_id. Must be stable across runs or every ID changes.
    Env var wins so the key can be injected in a real deployment.
    """
    env = os.environ.get("SIGVER_CARD_ID_SECRET")
    if env:
        return env.encode()
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text().strip().encode()
    key = secrets.token_hex(32)
    SECRET_FILE.write_text(key)
    print(f"!! Generated a new card_id key at {SECRET_FILE}")
    print("!! Back this up. Losing it means every card_id changes on the next run.")
    return key.encode()


_SECRET_KEY = None


def make_card_id(rel_path: str) -> str:
    """Opaque, stable, non-reversible surrogate for the account number."""
    global _SECRET_KEY
    if _SECRET_KEY is None:
        _SECRET_KEY = load_or_create_secret()
    digest = hmac.new(_SECRET_KEY, rel_path.encode(), hashlib.sha256).hexdigest()
    return f"c_{digest[:12]}"


# ---- geometry helpers ----
def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def dedupe(boxes):
    """
    Highest confidence first; drop anything overlapping an already-kept box.
    Returns (kept, dropped). A duplicate crop would otherwise become a fake 'genuine pair'
    that is trivially easy and silently inflates val/test scores.
    """
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i][4])
    kept, dropped = [], []
    for i in order:
        box = boxes[i][:4]
        overlap = max((iou(box, k[:4]) for k in kept), default=0.0)
        if overlap < DEDUPE_IOU:
            kept.append(boxes[i])
        else:
            dropped.append((boxes[i], overlap))
    return kept, dropped


def max_iou_against_others(box, others):
    return max((iou(box[:4], o[:4]) for o in others if o is not box), default=0.0)


def order_by_position(boxes):
    """
    Top-to-bottom, then left-to-right within a row. Position ordering (not confidence
    ordering) is what makes crop IDs stable when the model or threshold changes.
    """
    if not boxes:
        return []
    by_y = sorted(boxes, key=lambda b: b[1])
    rows, current = [], [by_y[0]]
    for b in by_y[1:]:
        prev = current[-1]
        prev_h = max(prev[3] - prev[1], 1.0)
        c_b = (b[1] + b[3]) / 2.0
        c_p = (prev[1] + prev[3]) / 2.0
        if abs(c_b - c_p) < ROW_TOL * prev_h:
            current.append(b)
        else:
            rows.append(current)
            current = [b]
    rows.append(current)

    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


DETECTION_FIELDS = [
    "crop_id", "crop_path", "card_id", "crop_index",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",          # raw detector box, source coords
    "pad_x", "pad_y",                                     # padding actually applied
    "card_width", "card_height",
    "width", "height", "aspect",                          # of the saved PNG
    "detector_conf", "max_iou_other", "checksum", "crop_version",
]
CARD_FIELDS = [
    "card_id", "card_width", "card_height",
    "n_raw", "n_deduped", "n_saved", "status", "note",
]


def main():
    from rfdetr import RFDETRNano

    DATA_DIR.mkdir(exist_ok=True)
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    SECRET_DIR.mkdir(exist_ok=True)

    # ---- 1. Unzip dataset ----
    if not EXTRACT_DIR.exists():
        if not ZIP_PATH.exists():
            raise SystemExit(
                f"Neither {EXTRACT_DIR} nor {ZIP_PATH} exists. Restore the source cards first."
            )
        print("Unzipping dataset...")
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(EXTRACT_DIR)
    else:
        print("Dataset already extracted, skipping unzip.")

    # ---- 2. Load model ----
    print(f"Loading model on {DEVICE}...")
    model = RFDETRNano(pretrain_weights=str(CHECKPOINT_PATH), device=DEVICE)
    model.optimize_for_inference()

    # ---- 3. Collect source images ----
    image_paths = sorted(
        p for p in EXTRACT_DIR.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    )
    print(f"Found {len(image_paths)} source cards")

    rel_paths = [p.relative_to(EXTRACT_DIR).as_posix() for p in image_paths]
    if len(set(rel_paths)) != len(rel_paths):
        raise SystemExit("Duplicate relative paths - check the archive.")

    card_ids = {}
    for rel in rel_paths:
        cid = make_card_id(rel)
        if cid in card_ids:
            raise SystemExit(f"card_id collision between {rel} and {card_ids[cid]}")
        card_ids[cid] = rel

    # ---- 4. Detect, crop, record ----
    detection_rows, card_rows = [], []
    n_dropped_dupes = 0
    n_degenerate = 0
    n_failed = 0

    for img_path, rel in tqdm(list(zip(image_paths, rel_paths)), desc="cards"):
        card_id = make_card_id(rel)

        try:
            image = Image.open(img_path).convert("RGB")   # COLOUR - B4 needs HSV for stamps
        except Exception as exc:
            card_rows.append({
                "card_id": card_id, "card_width": "", "card_height": "",
                "n_raw": 0, "n_deduped": 0, "n_saved": 0,
                "status": "UNREADABLE", "note": type(exc).__name__,
            })
            n_failed += 1
            continue

        W, H = image.size

        try:
            detections = model.predict(image, threshold=THRESHOLD)
        except Exception as exc:
            card_rows.append({
                "card_id": card_id, "card_width": W, "card_height": H,
                "n_raw": 0, "n_deduped": 0, "n_saved": 0,
                "status": "DETECT_FAILED", "note": type(exc).__name__,
            })
            n_failed += 1
            continue

        confs = getattr(detections, "confidence", None)
        raw = []
        for i, box in enumerate(detections.xyxy):
            x1, y1, x2, y2 = [float(v) for v in box]
            conf = float(confs[i]) if confs is not None else float("nan")
            raw.append((x1, y1, x2, y2, conf))

        kept, dropped = dedupe(raw)
        n_dropped_dupes += len(dropped)
        ordered = order_by_position(kept)

        if not ordered:
            card_rows.append({
                "card_id": card_id, "card_width": W, "card_height": H,
                "n_raw": len(raw), "n_deduped": 0, "n_saved": 0,
                "status": "NO_DETECTION", "note": "",
            })
            continue

        n_saved = 0
        notes = []
        for idx, box in enumerate(ordered):
            x1, y1, x2, y2, conf = box
            crop_id = f"{card_id}_c{idx:02d}"

            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                notes.append(f"{crop_id}:DEGENERATE_BOX")
                n_degenerate += 1
                continue

            pad_x = max(PAD_MIN_PX, int(round(PAD_FRAC * bw)))
            pad_y = max(PAD_MIN_PX, int(round(PAD_FRAC * bh)))
            cx1 = max(0, int(x1) - pad_x)
            cy1 = max(0, int(y1) - pad_y)
            cx2 = min(W, int(x2) + pad_x)
            cy2 = min(H, int(y2) + pad_y)
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                notes.append(f"{crop_id}:EMPTY_AFTER_CLAMP")
                n_degenerate += 1
                continue

            out_path = CROP_DIR / f"{crop_id}.png"
            try:
                crop = image.crop((cx1, cy1, cx2, cy2))
                crop.save(out_path, format="PNG")
            except Exception as exc:
                notes.append(f"{crop_id}:SAVE_FAILED:{type(exc).__name__}")
                n_failed += 1
                continue

            cw, ch = crop.size
            detection_rows.append({
                "crop_id": crop_id,
                "crop_path": out_path.relative_to(BASE_DIR).as_posix(),
                "card_id": card_id,
                "crop_index": idx,
                "bbox_x1": round(x1, 2), "bbox_y1": round(y1, 2),
                "bbox_x2": round(x2, 2), "bbox_y2": round(y2, 2),
                "pad_x": pad_x, "pad_y": pad_y,
                "card_width": W, "card_height": H,
                "width": cw, "height": ch,
                "aspect": round(cw / ch, 3) if ch else "",
                "detector_conf": round(conf, 4),
                "max_iou_other": round(max_iou_against_others(box, ordered), 3),
                "checksum": md5_of(out_path),
                "crop_version": CROP_VERSION,
            })
            n_saved += 1

        card_rows.append({
            "card_id": card_id, "card_width": W, "card_height": H,
            "n_raw": len(raw), "n_deduped": len(ordered), "n_saved": n_saved,
            "status": "OK" if n_saved else "NO_USABLE_CROP",
            "note": ";".join(notes),
        })

    # ---- 5. Write outputs ----
    with open(DETECTIONS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETECTION_FIELDS)
        w.writeheader()
        w.writerows(detection_rows)

    with open(CARDS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CARD_FIELDS)
        w.writeheader()
        w.writerows(card_rows)

    with open(LOOKUP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["card_id", "source_rel_path"])
        for rel in rel_paths:
            w.writerow([make_card_id(rel), rel])

    # ---- 6. Reconciliation ----
    on_disk = len(list(CROP_DIR.glob("*.png")))
    per_card = {}
    for r in detection_rows:
        per_card[r["card_id"]] = per_card.get(r["card_id"], 0) + 1
    hist = {}
    for cid in card_ids:
        n = per_card.get(cid, 0)
        hist[n] = hist.get(n, 0) + 1

    print("\n----- B0 RECONCILIATION -----")
    print(f"source cards            : {len(image_paths)}")
    print(f"cards.csv rows          : {len(card_rows)}")
    print(f"crops written           : {len(detection_rows)}")
    print(f"PNG files on disk       : {on_disk}")
    print(f"duplicate boxes dropped : {n_dropped_dupes}")
    print(f"degenerate boxes skipped: {n_degenerate}")
    print(f"failures (read/save)    : {n_failed}")
    print("\ncrops per card:")
    for k in sorted(hist):
        print(f"  {k}: {hist[k]} cards")

    if len(card_rows) != len(image_paths):
        raise SystemExit("cards.csv does not cover every source card")
    if on_disk != len(detection_rows):
        raise SystemExit(
            f"crop files on disk ({on_disk}) != rows in detections.csv "
            f"({len(detection_rows)}) - stale crops from an earlier run? Clear data/crops/."
        )

    print("\nReconciliation OK.")
    print(f"  {DETECTIONS_CSV}")
    print(f"  {CARDS_CSV}")
    print(f"  {LOOKUP_CSV}   <-- contains account numbers, never commit")


if __name__ == "__main__":
    main()
