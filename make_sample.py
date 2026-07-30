"""
Build a representative SAMPLE by pulling a few random cards from each group folder.
Run the cropper on this sample to gauge how well detection works before committing
to a big labeling/fine-tuning effort.

Run:  python make_sample.py
Then set INPUT_DIR = "sample" in crop_signatures.py and run that.
"""

import random
import shutil
from pathlib import Path

GROUPED_DIR = "grouped"     # output of the grouping step
SAMPLE_DIR = "to_label"     # where the sampled cards get copied
PER_GROUP   = 35           # how many random cards to take from each group
SEED        = 42            # fixed seed = same sample every run (reproducible)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def main():
    random.seed(SEED)
    out = Path(SAMPLE_DIR)
    out.mkdir(exist_ok=True)

    grouped = Path(GROUPED_DIR)
    if not grouped.exists():
        print(f"'{GROUPED_DIR}/' not found. Run the grouping script first.")
        return

    total = 0
    for group_folder in sorted(p for p in grouped.iterdir() if p.is_dir()):
        imgs = [p for p in group_folder.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        if not imgs:
            continue
        picks = random.sample(imgs, min(PER_GROUP, len(imgs)))
        for src in picks:
            # prefix with group name so we can see which layout each sample came from
            dest = out / f"{group_folder.name}__{src.name}"
            shutil.copy2(src, dest)
            total += 1
        print(f"{group_folder.name:>12}: took {len(picks)} of {len(imgs)}")

    print(f"\nCopied {total} sample cards into '{SAMPLE_DIR}/'.")
    print("Now set INPUT_DIR = \"sample\" in crop_signatures.py and run it.")


if __name__ == "__main__":
    main()
