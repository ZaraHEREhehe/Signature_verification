"""
Stage B3 - measure every crop and decide which ones the model may train on.

Writes data/qc.csv. build_manifest.py merges it, so the manifest stays regenerable and
this script never edits it directly.

Quarantined crops are NOT deleted. They stay on disk and stay in the manifest, because
they are the only honest test set for the production quality gate - the thing that will
decide, live, whether an incoming cheque crop is good enough to score at all.

Thresholds below were set by measuring all 2,090 active crops and eyeballing the crops
each rule catches, not copied from a template. The measurements are stored alongside the
verdict so thresholds can be retuned later without recomputing anything.

Run:  python compute_qc.py
      python compute_qc.py --report    (distribution table + what each rule catches)
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import sigproc

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
QC_CSV = DATA_DIR / "qc.csv"

# ---- thresholds (measured; see module docstring) ----
MIN_WIDTH = 80          # catches 50 crops (2.4%)
MIN_HEIGHT = 40         # catches 20 crops (1.0%)
MIN_ASPECT = 0.8        # catches 33 crops (1.6%) - taller than wide is a broken box
MAX_ASPECT = 6.0        # catches 0 today; a guard for future data
MIN_INK = 0.04          # catches 9 - blank boxes, "VOID", signatures too faint to verify
MAX_INK = 0.45          # catches 55 - crop swamped by a thick or badly clipped stroke
MAX_RED = 0.30          # catches 45 - signature buried under red pen annotation
MIN_MARGIN = 0.005      # catches 28 - signature runs off the edge, i.e. the box clipped it

QC_FIELDS = [
    "crop_id", "qc_status", "qc_reason",
    "ink_coverage", "raw_coverage", "red_fraction", "border_margin",
    "width", "height", "aspect",
]


def verdict(m):
    """Return (status, [reasons]). Multiple reasons are expected and all are kept."""
    r = []
    if m["width"] < MIN_WIDTH:
        r.append("TOO_NARROW")
    if m["height"] < MIN_HEIGHT:
        r.append("TOO_SHORT")
    if m["aspect"] < MIN_ASPECT:
        r.append("TOO_TALL")
    if m["aspect"] > MAX_ASPECT:
        r.append("TOO_WIDE")
    if m["ink_coverage"] < MIN_INK:
        r.append("LOW_INK")
    if m["ink_coverage"] > MAX_INK:
        r.append("HIGH_INK")
    if m["red_fraction"] > MAX_RED:
        r.append("RED_HEAVY")
    if m["border_margin"] is not None and m["border_margin"] <= MIN_MARGIN:
        r.append("CUT_OFF")
    return ("QUARANTINE" if r else "OK"), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print distributions and rule hits")
    args = ap.parse_args()

    if not MANIFEST_CSV.exists():
        raise SystemExit(f"Missing {MANIFEST_CSV}. Run build_manifest.py first.")

    with open(MANIFEST_CSV, newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    rows, skipped = [], 0
    for r in manifest:
        # crops the human already retired need no measuring
        if r["qc_status"] == "DROP":
            skipped += 1
            continue
        path = BASE_DIR / r["crop_path"]
        m = sigproc.measure(sigproc.load_bgr(path))
        status, reasons = verdict(m)
        rows.append({
            "crop_id": r["crop_id"],
            "qc_status": status,
            "qc_reason": ";".join(reasons),
            "ink_coverage": m["ink_coverage"],
            "raw_coverage": m["raw_coverage"],
            "red_fraction": m["red_fraction"],
            "border_margin": "" if m["border_margin"] is None else m["border_margin"],
            "width": m["width"], "height": m["height"], "aspect": m["aspect"],
        })

    DATA_DIR.mkdir(exist_ok=True)
    try:
        f = open(QC_CSV, "w", newline="", encoding="utf-8")
    except PermissionError:
        raise SystemExit(f"Cannot write {QC_CSV.name} - close it in Excel and re-run.")
    with f:
        w = csv.DictWriter(f, fieldnames=QC_FIELDS)
        w.writeheader()
        w.writerows(rows)

    status_counts = Counter(r["qc_status"] for r in rows)
    reason_counts = Counter(x for r in rows for x in r["qc_reason"].split(";") if x)

    print("----- B3 QUALITY GATE -----")
    print(f"measured        : {len(rows)}   (skipped {skipped} already marked DROP)")
    for s, n in sorted(status_counts.items()):
        print(f"  {s:<12}: {n:5d}  {100*n/len(rows):5.2f}%")
    print("\nreasons (a crop can trip several):")
    for reason, n in reason_counts.most_common():
        print(f"  {reason:<12}: {n:5d}")

    multi = sum(1 for r in rows if r["qc_reason"].count(";") >= 1)
    print(f"\ncrops with >1 reason: {multi}")

    if args.report:
        print("\n----- DISTRIBUTIONS -----")
        print("%-14s " % "percentile" + " ".join("%7s" % p for p in
              ["min", "1", "5", "25", "50", "75", "95", "99", "max"]))
        for k in ["ink_coverage", "raw_coverage", "red_fraction", "border_margin", "aspect"]:
            v = np.array([float(r[k]) for r in rows if r[k] != ""], dtype=float)
            print("%-14s " % k + " ".join("%7.3f" % x
                  for x in np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100])))

    print(f"\nB3 OK -> {QC_CSV}")
    print("Now re-run: python build_manifest.py   (merges these verdicts into the manifest)")


if __name__ == "__main__":
    main()
