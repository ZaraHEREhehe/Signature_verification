"""
Stage B5 - assign every card to train / validation / calibration / test.

Splits by CARD, never by crop or by individual signatory - two reasons, both from the plan:
  * two signatures from one card share the same paper, scan and stamps. Splitting them
    apart lets the model cheat on paper texture instead of handwriting.
  * a joint account's two signatories live on the same card and must land in the same
    split for the same reason - and since signatory_id is always "{card_id}" or
    "{card_id}_{suffix}", splitting by card_id already guarantees this.

The assignment is a deterministic hash of card_id, not a random shuffle:
  * re-running this script is a no-op - always the same answer for the same card
  * adding new cards later does not reshuffle the ones already split
  * this file is machine-generated and always safe to regenerate from scratch - unlike B2's
    hand labels, there is nothing here that re-running could destroy

Writes data/splits.csv (card_id, split). build_manifest.py merges it into manifest.csv's
"split" column, the same way compute_qc.py's qc.csv gets merged in.

Run:  python make_splits.py
      python make_splits.py --report     (per-split card/crop/signatory counts)
Then: python build_manifest.py           (merges splits.csv into manifest.csv)
"""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"

# Fractions from the plan, section 9. Must sum to 1.0.
SPLIT_FRACS = [
    ("train", 0.60),
    ("val", 0.12),
    ("calibration", 0.10),
    ("test", 0.18),
]
assert abs(sum(f for _, f in SPLIT_FRACS) - 1.0) < 1e-9

SPLIT_VERSION = "b5-v1"  # bump only to deliberately reshuffle every card; never bump casually


def assign(card_id: str) -> str:
    """Deterministic bucket for one card. Stable across re-runs, and unaffected by other
    cards being added or removed - each card's fate depends only on its own id."""
    digest = hashlib.sha256(f"{SPLIT_VERSION}:{card_id}".encode()).hexdigest()
    u = int(digest, 16) / 16 ** len(digest)  # uniform float in [0, 1)
    acc = 0.0
    for name, frac in SPLIT_FRACS:
        acc += frac
        if u < acc:
            return name
    return SPLIT_FRACS[-1][0]  # floating-point rounding guard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true",
                    help="print OK-crop and trainable-signatory counts per split")
    args = ap.parse_args()

    if not MANIFEST_CSV.exists():
        raise SystemExit(f"Missing {MANIFEST_CSV}. Run build_manifest.py first.")

    with open(MANIFEST_CSV, newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    card_ids = sorted({r["card_id"] for r in manifest})
    rows = [{"card_id": cid, "split": assign(cid)} for cid in card_ids]

    try:
        f = open(SPLITS_CSV, "w", newline="", encoding="utf-8")
    except PermissionError:
        raise SystemExit(f"Cannot write {SPLITS_CSV.name} - close it in Excel and re-run.")
    with f:
        w = csv.DictWriter(f, fieldnames=["card_id", "split"])
        w.writeheader()
        w.writerows(rows)

    split_of = {r["card_id"]: r["split"] for r in rows}

    print("----- B5 SPLIT -----")
    print(f"cards   : {len(card_ids)}")
    counts = Counter(split_of.values())
    for name, frac in SPLIT_FRACS:
        n = counts[name]
        print(f"  {name:<12}: {n:5d} cards  ({100 * n / len(card_ids):5.1f}%, target {100 * frac:.0f}%)")

    if args.report:
        # Crop- and signatory-level view, restricted to OK crops - what training and eval
        # actually see. Every crop inherits its card's split.
        crops_by_split = Counter()
        sig_ok_count = defaultdict(lambda: defaultdict(int))  # split -> signatory_id -> OK count
        for r in manifest:
            if r["qc_status"] != "OK":
                continue
            s = split_of.get(r["card_id"], "")
            crops_by_split[s] += 1
            sig_ok_count[s][r["signatory_id"]] += 1

        print("\n----- OK crops / trainable signatories per split -----")
        for name, frac in SPLIT_FRACS:
            n_crops = crops_by_split[name]
            sigs = sig_ok_count[name]
            trainable = sum(1 for n in sigs.values() if n >= 2)
            print(f"  {name:<12}: {n_crops:5d} OK crops, {len(sigs):5d} signatories, "
                  f"{trainable:5d} trainable (>=2 OK crops)")

        print("\nNote (plan section 9): the calibration and test groups are small by design.")
        print("~155 test pairs means a single wrong decision moves the reported error rate by")
        print("~0.6% - the plan recommends k-fold cross-validation across the non-training")
        print("groups for the final accuracy report, not a single pass over these counts.")

    print(f"\nB5 OK -> {SPLITS_CSV}")
    print("Next: python build_manifest.py   (merges splits.csv into manifest.csv)")


if __name__ == "__main__":
    main()
