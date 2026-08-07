"""
Stage B2 helper - cut signature crops by hand where the detector got the boxes wrong.

Use this when a signature was split across two boxes, or the detector's box clipped part
of it. Rather than dropping the card, you specify the correct box once and get a clean
crop that behaves exactly like a detected one.

Padding, PNG encoding and checksums come from run_inference.py, so a manual crop is
byte-for-byte the same kind of artefact as an automatic one.

Input   data/manual_crops.csv
            card_id,new_index,bbox_x1,bbox_y1,bbox_x2,bbox_y2,note
        Coordinates are RAW (unpadded) boxes in source-card pixels - the same
        convention as bbox_* in detections.csv. Padding is applied for you.

Output  data/crops/<card_id>_m<NN>.png      the crop
        data/manual_detections.csv          merged into the manifest by build_manifest.py

Manual crops are named _mNN so they can never collide with the detector's _cNN.

Run:  python make_manual_crops.py
"""

import csv
import sys
from pathlib import Path

from PIL import Image

# Single source of truth for padding / versioning - never re-implement it here.
from run_inference import (
    BASE_DIR, CROP_DIR, EXTRACT_DIR, LOOKUP_CSV,
    PAD_FRAC, PAD_MIN_PX, DETECTION_FIELDS, md5_of,
)

DATA_DIR = BASE_DIR / "data"
MANUAL_SPEC_CSV = DATA_DIR / "manual_crops.csv"
MANUAL_DETECTIONS_CSV = DATA_DIR / "manual_detections.csv"
MANUAL_CROP_VERSION = "crop-v2.0-manual"


def load_lookup():
    if not LOOKUP_CSV.exists():
        raise SystemExit(f"Missing {LOOKUP_CSV}. Run run_inference.py first.")
    with open(LOOKUP_CSV, newline="", encoding="utf-8") as f:
        return {r["card_id"]: r["source_rel_path"] for r in csv.DictReader(f)}


def main():
    if not MANUAL_SPEC_CSV.exists():
        raise SystemExit(
            f"No {MANUAL_SPEC_CSV}.\n"
            "Create it with columns: card_id,new_index,bbox_x1,bbox_y1,bbox_x2,bbox_y2,note"
        )

    lookup = load_lookup()
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANUAL_SPEC_CSV, newline="", encoding="utf-8") as f:
        specs = list(csv.DictReader(f))

    rows, errors = [], []
    for spec in specs:
        card_id = spec["card_id"].strip()
        if card_id not in lookup:
            errors.append(f"{card_id}: not in card_lookup.csv")
            continue

        src = EXTRACT_DIR / lookup[card_id]
        if not src.exists():
            errors.append(f"{card_id}: source card missing at {src}")
            continue

        idx = int(spec["new_index"])
        crop_id = f"{card_id}_m{idx:02d}"

        x1, y1, x2, y2 = (float(spec[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2"))
        if x2 <= x1 or y2 <= y1:
            errors.append(f"{crop_id}: bbox is empty or inverted")
            continue

        image = Image.open(src).convert("RGB")
        W, H = image.size
        if x2 > W or y2 > H:
            errors.append(f"{crop_id}: bbox {x1},{y1},{x2},{y2} falls outside {W}x{H}")
            continue

        bw, bh = x2 - x1, y2 - y1
        pad_x = max(PAD_MIN_PX, int(round(PAD_FRAC * bw)))
        pad_y = max(PAD_MIN_PX, int(round(PAD_FRAC * bh)))
        cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
        cx2, cy2 = min(W, int(x2) + pad_x), min(H, int(y2) + pad_y)

        out_path = CROP_DIR / f"{crop_id}.png"
        crop = image.crop((cx1, cy1, cx2, cy2))
        crop.save(out_path, format="PNG")
        cw, ch = crop.size

        rows.append({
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
            "detector_conf": 1.0,          # hand-drawn box, not a model score
            "max_iou_other": 0.0,
            "checksum": md5_of(out_path),
            "crop_version": MANUAL_CROP_VERSION,
        })
        print(f"  {crop_id}  {cw}x{ch}  <- {spec.get('note', '')}")

    seen = set()
    for r in rows:
        if r["crop_id"] in seen:
            errors.append(f"duplicate crop_id in manual_crops.csv: {r['crop_id']}")
        seen.add(r["crop_id"])

    if errors:
        print("\n----- ERRORS -----")
        for e in errors:
            print(f"  X {e}")
        sys.exit(1)

    with open(MANUAL_DETECTIONS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETECTION_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} manual crop(s) -> {MANUAL_DETECTIONS_CSV}")
    print("Now re-run: python build_manifest.py")


if __name__ == "__main__":
    main()
