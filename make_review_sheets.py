"""
Stage B2 helper - render one annotated image per card awaiting review.

Each sheet shows the FULL source card with every active crop box drawn on it, labelled
with its crop_id suffix, the proposed signatory letter and any automatic flag. Reviewing
the whole card is the point: a box that clipped part of a signature looks like a perfectly
normal crop on its own, and is only obvious against the card it came from.

Input   data/joint_account_review.csv   (written by build_manifest.py)
        secret/card_lookup.csv          (to find the source card)

Output  data/review_sheets/NN_<card_id>.png   numbered in review-queue order

Run:  python make_review_sheets.py
"""

import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from run_inference import BASE_DIR, EXTRACT_DIR, LOOKUP_CSV

DATA_DIR = BASE_DIR / "data"
REVIEW_CSV = DATA_DIR / "joint_account_review.csv"
SHEET_DIR = DATA_DIR / "review_sheets"

MAX_WIDTH = 1600          # upscale small strips so thin strokes stay readable
BAND_H = 46               # header strip height
COLOURS = {
    "A": (0, 110, 255), "B": (220, 30, 30), "C": (0, 160, 60), "D": (170, 0, 190),
    "DROP": (255, 140, 0),
}


def load_font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    if not REVIEW_CSV.exists():
        raise SystemExit(f"Missing {REVIEW_CSV}. Run build_manifest.py first.")

    with open(LOOKUP_CSV, newline="", encoding="utf-8") as f:
        lookup = {r["card_id"]: r["source_rel_path"] for r in csv.DictReader(f)}

    with open(REVIEW_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_card = defaultdict(list)
    for r in rows:
        by_card[r["card_id"]].append(r)

    # bbox columns live in the manifest, not the review CSV - join on crop_id
    with open(DATA_DIR / "manifest.csv", newline="", encoding="utf-8") as f:
        boxes = {m["crop_id"]: m for m in csv.DictReader(f)}

    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    for old in SHEET_DIR.glob("*.png"):
        old.unlink()

    font = load_font(20)
    small = load_font(16)

    for n, card_id in enumerate(sorted(by_card), 1):
        crops = by_card[card_id]
        src = EXTRACT_DIR / lookup[card_id]
        if not src.exists():
            print(f"  ! {card_id}: source card missing at {src}")
            continue

        card = Image.open(src).convert("RGB")
        scale = MAX_WIDTH / card.width if card.width < MAX_WIDTH else 1.0
        if scale != 1.0:
            card = card.resize((int(card.width * scale), int(card.height * scale)),
                               Image.LANCZOS)

        sheet = Image.new("RGB", (card.width, card.height + BAND_H), (255, 255, 255))
        sheet.paste(card, (0, BAND_H))
        d = ImageDraw.Draw(sheet)

        d.text((10, 12), f"[{n}]  {card_id}   {len(crops)} crop(s)   "
                         f"-> fill signatory_suffix for EVERY row",
               fill=(20, 20, 20), font=font)

        for r in crops:
            m = boxes.get(r["crop_id"])
            if not m:
                continue
            proposed = r["proposed_suffix"]
            colour = COLOURS.get(proposed, (90, 90, 90))
            x1, y1 = float(m["bbox_x1"]) * scale, float(m["bbox_y1"]) * scale + BAND_H
            x2, y2 = float(m["bbox_x2"]) * scale, float(m["bbox_y2"]) * scale + BAND_H
            d.rectangle([x1, y1, x2, y2], outline=colour, width=3)

            tag = r["crop_id"].rsplit("_", 1)[-1]          # c00 / m01
            label = f"{tag} -> {proposed}"
            if r["flags"]:
                label += f"  [{r['flags']}]"
            ty = max(BAND_H + 2, y1 - 20)
            tw = d.textlength(label, font=small)
            d.rectangle([x1, ty, x1 + tw + 8, ty + 20], fill=colour)
            d.text((x1 + 4, ty + 2), label, fill=(255, 255, 255), font=small)

        out = SHEET_DIR / f"{n:02d}_{card_id}.png"
        sheet.save(out)
        print(f"  {out.name}  ({len(crops)} crops, proposed "
              f"{''.join(r['proposed_suffix'] for r in crops)})")

    print(f"\n{len(by_card)} sheet(s) -> {SHEET_DIR}")
    print("Open that folder, flip through the images, then fill data/signatory_labels.csv")


if __name__ == "__main__":
    main()
