"""
Stage B4 - clean every crop the B3 quality gate passed, the same way training and live
verification will see it.

Calls sigproc.preprocess() - the one function enrolment and verification both use - on
every OK crop, and writes the result to data/clean/. Writes data/preprocess.csv alongside
it, same pattern as compute_qc.py: this script never touches manifest.csv, so the whole
thing is safe to re-run and always rebuilt from scratch (see the plan's stage diagram).

Quarantined and DROPed crops are skipped. They never reach a customer's stored fingerprint
in production - the QC gate rejects them before preprocessing ever runs - so there is
nothing to clean here. They stay untouched in data/crops/ for testing the CAN'T TELL gate
(see compute_qc.py's docstring).

Run:  python preprocess_signatures.py
      python preprocess_signatures.py --report        (deskew / line-removal distribution)
      python preprocess_signatures.py --sample 50      (quick run on a random subset)
"""

import argparse
import csv
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np

import sigproc

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
CLEAN_DIR = DATA_DIR / "clean"
PREPROCESS_CSV = DATA_DIR / "preprocess.csv"

PREPROCESS_FIELDS = [
    "crop_id", "clean_path", "preproc_version",
    "line_removal_skipped", "deskew_deg", "ink_px", "checksum",
]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def process_one(row):
    """Returns a PREPROCESS_FIELDS dict, or raises - caller decides what a failure means."""
    crop_id = row["crop_id"]
    bgr = sigproc.load_bgr(BASE_DIR / row["crop_path"])
    canvas, meta = sigproc.preprocess(bgr)

    out_path = CLEAN_DIR / f"{crop_id}.png"
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise IOError("PNG encode failed")
    buf.tofile(str(out_path))

    return {
        "crop_id": crop_id,
        "clean_path": str(out_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "preproc_version": meta["preproc_version"],
        "line_removal_skipped": meta["line_removal_skipped"],
        "deskew_deg": meta["deskew_deg"],
        "ink_px": meta["ink_px"],
        "checksum": md5_of(out_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print deskew/line-removal distribution")
    ap.add_argument("--sample", type=int, default=None, help="process only N random OK crops")
    ap.add_argument("--seed", type=int, default=0, help="random seed for --sample")
    args = ap.parse_args()

    if not MANIFEST_CSV.exists():
        raise SystemExit(f"Missing {MANIFEST_CSV}. Run build_manifest.py first.")

    with open(MANIFEST_CSV, newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    targets = [r for r in manifest if r["qc_status"] == "OK"]
    not_ok = len(manifest) - len(targets)

    if args.sample is not None:
        random.Random(args.seed).shuffle(targets)
        targets = targets[:args.sample]

    try:
        CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        raise SystemExit(f"Cannot create {CLEAN_DIR} - check permissions and re-run.")

    rows, failures = [], []
    for row in targets:
        try:
            rows.append(process_one(row))
        except PermissionError:
            raise SystemExit(f"Cannot write into {CLEAN_DIR.name} - close its files elsewhere and re-run.")
        except Exception as e:
            failures.append((row["crop_id"], str(e)))

    try:
        f = open(PREPROCESS_CSV, "w", newline="", encoding="utf-8")
    except PermissionError:
        raise SystemExit(f"Cannot write {PREPROCESS_CSV.name} - close it in Excel and re-run.")
    with f:
        w = csv.DictWriter(f, fieldnames=PREPROCESS_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print("----- B4 PREPROCESSING -----")
    print(f"OK crops in manifest : {len(manifest) - not_ok}")
    print(f"processed            : {len(rows)}" + (f" (sampled from {len(manifest) - not_ok})" if args.sample else ""))
    print(f"skipped (not OK)     : {not_ok}")
    if failures:
        print(f"FAILED               : {len(failures)}")
        for crop_id, err in failures[:10]:
            print(f"  {crop_id}: {err}")
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more")

    if args.report and rows:
        angles = np.array([float(r["deskew_deg"]) for r in rows])
        line_skipped = sum(1 for r in rows if r["line_removal_skipped"] in (True, "True"))
        print("\n----- DESKEW -----")
        zero = int((angles == 0).sum())
        capped = int((np.abs(angles) >= sigproc.MAX_ROTATION_DEG).sum())
        print(f"zero rotation   : {zero:5d}  {100 * zero / len(angles):5.1f}%")
        print(f"capped at +-{sigproc.MAX_ROTATION_DEG:.0f}   : {capped:5d}  {100 * capped / len(angles):5.1f}%")
        nz = np.abs(angles[angles != 0])
        if len(nz):
            print("nonzero |angle| percentiles (50/75/90/95/100): " +
                  " ".join(f"{x:.1f}" for x in np.percentile(nz, [50, 75, 90, 95, 100])))
        print(f"\nline removal guard tripped (kept as-is): {line_skipped}  "
              f"{100 * line_skipped / len(rows):.1f}%")

    print(f"\nB4 OK -> {PREPROCESS_CSV}")
    print(f"Cleaned images -> {CLEAN_DIR}")


if __name__ == "__main__":
    main()
