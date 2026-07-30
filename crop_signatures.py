"""
Batch signature cropper using the fine-tuned YOLOv8n model
(Thunderhead-exe/Hand-Signature-Extraction).

Approach:
  - Runs detection at SEVERAL resolutions and MERGES the results (multi-scale union).
    The base model is small and jittery: it catches a signature at one resolution and
    misses it at another. Running several scales and combining recovers the misses.
  - Drops stamps/seals by SHAPE: signatures are wide, stamps are round.
  - Saves crops anonymously as sig_001.png, sig_002.png ...

Run:   python crop_signatures.py       (on Windows use 'python', not 'python3')
"""

from pathlib import Path
from ultralytics import YOLO
from PIL import Image

# ---- SETTINGS you can change ----
MODEL_PATH  = "Hand-Signature-Extraction/app/model/yolo_v8n_finetuned_hand_signatures.pt"
INPUT_DIR   = "sample"          # folder with your card / cheque images
OUTPUT_DIR  = "signatures"     # folder where crops get saved
SCALES      = [640, 960, 1280] # resolutions to try and merge. More scales = catches more, a bit slower.
CONFIDENCE  = 0.15             # low on purpose; shape filter removes stamps, union removes flukes
MIN_ASPECT_RATIO = 1.2         # keep boxes at least this much wider than tall (drops round stamps)
DEDUPE_IOU  = 0.5             # two boxes overlapping more than this are treated as the same signature
GRAYSCALE   = True             # save crops in grayscale (this is the OUTPUT, not the detection input)
PADDING     = 8               # pixels of margin around each signature
# ---------------------------------


def iou(a, b):
    """overlap between two boxes, 0..1"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0


def detect_signatures(model, img_path):
    """Run all scales, keep wide boxes, dedupe overlaps. Returns list of (box, conf)."""
    candidates = []
    for imgsz in SCALES:
        result = model.predict(str(img_path), conf=CONFIDENCE, imgsz=imgsz, verbose=False)[0]
        for b in result.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            w, h = x2 - x1, y2 - y1
            if h == 0 or (w / h) < MIN_ASPECT_RATIO:   # shape filter: drop stamps/seals
                continue
            candidates.append(([x1, y1, x2, y2], float(b.conf[0])))

    # dedupe: highest confidence first, drop anything that overlaps an already-kept box
    candidates.sort(key=lambda t: -t[1])
    kept = []
    for box, conf in candidates:
        if all(iou(box, k[0]) < DEDUPE_IOU for k in kept):
            kept.append((box, conf))
    return kept


def main():
    model = YOLO(MODEL_PATH)
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    image_files = sorted(
        p for p in Path(INPUT_DIR).iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )
    if not image_files:
        print(f"No images found in '{INPUT_DIR}/'. Put your card images there first.")
        return

    counter = 0
    no_detection = []

    for img_path in image_files:
        signatures = detect_signatures(model, img_path)

        if not signatures:
            no_detection.append(img_path.name)
            continue

        img = Image.open(img_path)
        W, H = img.size
        for box, conf in signatures:
            x1 = max(0, int(box[0]) - PADDING)
            y1 = max(0, int(box[1]) - PADDING)
            x2 = min(W, int(box[2]) + PADDING)
            y2 = min(H, int(box[3]) + PADDING)

            crop = img.crop((x1, y1, x2, y2))
            if GRAYSCALE:
                crop = crop.convert("L")

            counter += 1
            out_path = Path(OUTPUT_DIR) / f"sig_{counter:03d}.png"
            crop.save(out_path)
            print(f"  {img_path.name}  ->  {out_path.name}  (conf {conf:.2f})")

    print("\n----- DONE -----")
    print(f"Cropped {counter} signature(s) into '{OUTPUT_DIR}/'")
    if no_detection:
        print(f"\nNo signature found in {len(no_detection)} image(s) - check these by hand:")
        for name in no_detection:
            print(f"   - {name}")
        print("If these clearly have signatures, the base model is too weak for them -")
        print("the real fix is fine-tuning on your own labeled cards (see notes).")


if __name__ == "__main__":
    main()
