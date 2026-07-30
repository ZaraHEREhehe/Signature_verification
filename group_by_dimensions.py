"""
Stage 0 - Group card images by dimensions.

Cards of the same format usually share the same pixel dimensions, so grouping by
(width x height) clusters same-layout cards together. Each resulting folder can then
be handled with a fixed-coordinate crop (identical layout) or sent to the detector.

- COPIES files (originals are never modified/moved).
- Reads only image headers, so it's fast even on large datasets.
- Writes a manifest.csv you can use to split work with your partner.

Run:  python group_by_dimensions.py      (Windows: use 'python', not 'python3')
"""

import csv
import shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image

# ---- SETTINGS ----
INPUT_DIR    = "raw"            # folder containing all your card images (searched recursively)
OUTPUT_DIR   = "grouped"        # groups are created inside here as subfolders
GROUP_BY     = "aspect"         # "aspect"  -> group by shape (resolution-proof, RECOMMENDED for scans)
                               # "dimensions" -> group by exact WxH (only if all scans are same size)
AR_BUCKET    = 0.1             # aspect grouping: bucket width. 0.1 is a good start. Bigger = fewer groups.
ROUND_TO     = 1               # dimensions grouping only: pixel bucket. Try 10 to merge near-identical sizes.
ANONYMIZE    = False           # True -> rename copies to card_00001.jpg and log real names in
                               #         manifest.csv (good for redaction if filenames contain
                               #         account numbers). False -> keep original filenames.
# ------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def extract_account_id(stem):
    """
    Pull the account number out of the original filename.
    EDIT THIS ONE LINE to match how your files are named:
      - filename IS just the account number      -> return stem
      - "timestamp_account" (account after '_')   -> return stem.split('_')[-1]
      - "account_something" (account before '_')  -> return stem.split('_')[0]
    Default assumes the account number is the last underscore-separated chunk.
    """
    return stem.split('_')[-1] if '_' in stem else stem


def bucket(value):
    """Round a dimension to the nearest ROUND_TO, so near-identical sizes group together."""
    return int(round(value / ROUND_TO) * ROUND_TO)


def group_key(w, h):
    """Return the folder name for this image, based on GROUP_BY."""
    if GROUP_BY == "aspect":
        ar = (w / h) if h else 0
        ar_bucketed = round(ar / AR_BUCKET) * AR_BUCKET
        return f"ar_{ar_bucketed:.2f}"          # e.g. ar_0.70, ar_1.20, ar_2.90
    else:
        return f"{bucket(w)}x{bucket(h)}"        # e.g. 1700x2340


def main():
    in_root = Path(INPUT_DIR)
    if not in_root.exists():
        print(f"Input folder '{INPUT_DIR}' not found. Put your cards there (or fix INPUT_DIR).")
        return

    # find every image, recursively
    files = [p for p in in_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    if not files:
        print(f"No images found under '{INPUT_DIR}/'.")
        return

    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    groups = defaultdict(list)      # key -> [paths]
    unreadable = []
    manifest_rows = []
    seq = 0

    for path in sorted(files):
        try:
            with Image.open(path) as im:
                w, h = im.size            # header read only, no full decode
        except Exception:
            unreadable.append(path.name)
            continue

        groups[group_key(w, h)].append((path, w, h))

    # copy files into per-group folders
    for key, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        folder = Path(OUTPUT_DIR) / key
        folder.mkdir(parents=True, exist_ok=True)
        for src, w, h in items:
            if ANONYMIZE:
                seq += 1
                dest_name = f"card_{seq:05d}{src.suffix.lower()}"
            else:
                dest_name = src.name
            dest = folder / dest_name
            # avoid overwriting if two source files share a name
            if dest.exists() and not ANONYMIZE:
                dest = folder / f"{src.stem}__{src.parent.name}{src.suffix.lower()}"
            shutil.copy2(src, dest)
            manifest_rows.append({
                "account_id": extract_account_id(src.stem),
                "group": key,
                "new_name": dest.name,
                "original_path": str(src),
                "width": w,
                "height": h,
                "aspect_ratio": round(w / h, 3) if h else "",
            })

    # write manifest
    manifest_path = Path(OUTPUT_DIR) / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["account_id", "group", "new_name",
                                               "original_path", "width", "height",
                                               "aspect_ratio"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # summary
    print("\n----- GROUPING SUMMARY -----")
    print(f"grouped by: {GROUP_BY}")
    print(f"{len(files)} images -> {len(groups)} groups\n")
    print(f"{'GROUP':>12} | {'COUNT':>6}")
    print("-" * 24)
    for key, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"{key:>12} | {len(items):>6}")

    if unreadable:
        print(f"\nCould not read {len(unreadable)} file(s): {', '.join(unreadable[:10])}"
              + (" ..." if len(unreadable) > 10 else ""))

    print(f"\nManifest written to: {manifest_path}")
    print("Use the 'group' column to split folders between you and your partner.")
    if ANONYMIZE:
        print("\n*** manifest.csv is the SENSITIVE file - it maps card_id <-> account_id. ***")
        print("Keep it secure and OUT of any folder you share or use for training.")


if __name__ == "__main__":
    main()