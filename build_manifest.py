"""
Stage B1 — Build data/manifest.csv from the B0 detection output, and validate it hard.

Design rule: the manifest is ALWAYS regenerated, never hand-edited. Human decisions live
in data/signatory_labels.csv (written in B2). That way re-running this script can never
destroy hand-labelling work, and the manifest stays reproducible from its inputs.

Inputs
    data/detections.csv          from run_inference.py            (machine)
    data/cards.csv               from run_inference.py            (machine)
    data/signatory_labels.csv    joint-account labels, optional   (human, B2)
    data/qc.csv                  quality verdicts, optional       (machine, B3)
    data/splits.csv              train/val/cal/test, optional     (machine, B5)

Outputs
    data/manifest.csv                one row per crop, full field list
    data/joint_account_review.csv    pre-filled template for B2, only cards needing review

Columns filled by later stages are created here but left blank until that stage has run:
    qc_status/qc_reason/ink_coverage/red_fraction/border_margin -> B3, compute_qc.py
    split                                                       -> B5, make_splits.py

Run:  python build_manifest.py
      python build_manifest.py --skip-checksum      (faster; skips file integrity check)
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

DETECTIONS_CSV = DATA_DIR / "detections.csv"
MANUAL_DETECTIONS_CSV = DATA_DIR / "manual_detections.csv"
CARDS_CSV = DATA_DIR / "cards.csv"
LABELS_CSV = DATA_DIR / "signatory_labels.csv"
QC_CSV = DATA_DIR / "qc.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
REVIEW_CSV = DATA_DIR / "joint_account_review.csv"

# Source archive, only used to confirm cards.csv covers every card. Either name.
EXTRACT_DIR = next(
    (p for p in (BASE_DIR / "SS Card Sample Data", BASE_DIR / "SS_Card_Sample_Data") if p.exists()),
    None,
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

MANIFEST_FIELDS = [
    "crop_id", "crop_path", "card_id", "signatory_id", "label_source",
    "split", "qc_status", "qc_reason",
    "width", "height", "aspect",
    "ink_coverage", "red_fraction", "border_margin",
    "detector_conf", "max_iou_other",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "card_width", "card_height",
    "checksum", "crop_version",
]

DUPE_IOU_WARN = 0.35      # survived dedupe but still overlaps a sibling - worth a human look
NEST_CONTAIN_WARN = 0.80  # a crop this contained in a sibling is the same signature twice
ROW_TOL = 0.6             # two crops share a row if their y-centres differ by < this * height
JOINT_REVIEW_MIN = 3      # cards with this many crops or more are candidate joint accounts

errors = []
warnings = []


def fail(msg):
    errors.append(msg)


def warn(msg):
    warnings.append(msg)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bbox_of(row):
    return tuple(float(row[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2"))


def area_of(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def containment(a, b):
    """Fraction of box a that lies inside box b."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = area_of(a)
    return inter / aa if aa > 0 else 0.0


def find_nested(rows):
    """
    crop_id -> containment, for crops largely swallowed by a LARGER sibling.
    Catches the same signature detected twice at different extents, which IoU misses
    when one box sits inside the other.
    """
    boxes = [bbox_of(r) for r in rows]
    out = {}
    for i, a in enumerate(boxes):
        best = 0.0
        for j, b in enumerate(boxes):
            if i != j and area_of(a) < area_of(b):
                best = max(best, containment(a, b))
        if best >= NEST_CONTAIN_WARN:
            out[rows[i]["crop_id"]] = round(best, 3)
    return out


def find_adjacent(rows):
    """
    crop_id -> horizontal gap, for pairs sitting side by side on the same line with a
    small gap. Usually two legitimate specimens written next to each other, but
    occasionally one signature the detector split into two boxes. Rare enough that a
    human decides; too risky to auto-merge.
    """
    ordered = sorted(rows, key=lambda r: bbox_of(r)[0])
    out = {}
    for left, right in zip(ordered, ordered[1:]):
        a, b = bbox_of(left), bbox_of(right)
        overlap = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        shorter = max(1e-6, min(a[3] - a[1], b[3] - b[1]))
        gap = b[0] - a[2]
        min_w = min(a[2] - a[0], b[2] - b[0])
        if overlap / shorter >= 0.6 and gap < 0.20 * min_w:
            out[left["crop_id"]] = round(gap, 1)
            out[right["crop_id"]] = round(gap, 1)
    return out


def propose_suffixes(rows, nested):
    """
    Best guess at the A/B grouping, to be confirmed against the images:
      * a crop nested inside a larger sibling  -> DROP (same signature twice)
      * otherwise one letter per row band, since each signatory occupies a row of
        specimen boxes on the card
    rows must already be in crop_index (position) order.
    """
    boxes = [bbox_of(r) for r in rows]
    proposals = [None] * len(rows)
    for i, r in enumerate(rows):
        if r["crop_id"] in nested:
            proposals[i] = "DROP"

    letter, prev = 0, None
    for i, b in enumerate(boxes):
        if proposals[i] == "DROP":
            continue
        if prev is not None:
            prev_h = max(prev[3] - prev[1], 1.0)
            if abs((b[1] + b[3]) / 2 - (prev[1] + prev[3]) / 2) >= ROW_TOL * prev_h:
                letter += 1
        proposals[i] = chr(ord("A") + letter)
        prev = b
    return proposals


def open_for_write(path: Path):
    """
    Same as open(..., 'w') but turns the Windows 'file is open in Excel' error into a
    message that says what to do, instead of a traceback.
    """
    try:
        return open(path, "w", newline="", encoding="utf-8")
    except PermissionError:
        raise SystemExit(
            f"Cannot write {path.name} - it is open in another program.\n"
            f"Close {path} (Excel locks the file) and re-run."
        )


def read_csv(path: Path):
    if not path.exists():
        raise SystemExit(f"Missing input: {path}\nRun run_inference.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_labels():
    """
    data/signatory_labels.csv  ->  {crop_id: suffix}
    suffix "A"/"B"/... groups crops into distinct signatories on one card.
    suffix "DROP"        marks a crop whose signatory could not be resolved.
    """
    if not LABELS_CSV.exists():
        return {}
    labels = {}
    for row in read_csv(LABELS_CSV):
        crop_id = (row.get("crop_id") or "").strip()
        suffix = (row.get("signatory_suffix") or "").strip()
        if not crop_id or not suffix:
            continue
        labels[crop_id] = suffix
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-checksum", action="store_true",
                    help="skip md5 verification of every crop (faster, less safe)")
    args = ap.parse_args()

    detections = read_csv(DETECTIONS_CSV)
    manual = read_csv(MANUAL_DETECTIONS_CSV) if MANUAL_DETECTIONS_CSV.exists() else []
    manual_ids = {r["crop_id"] for r in manual}
    detections = detections + manual
    cards = read_csv(CARDS_CSV)
    labels = load_labels()
    qc = {r["crop_id"]: r for r in read_csv(QC_CSV)} if QC_CSV.exists() else {}
    splits = {r["card_id"]: r["split"] for r in read_csv(SPLITS_CSV)} if SPLITS_CSV.exists() else {}

    print(f"detections.csv : {len(detections) - len(manual)} rows")
    if manual:
        print(f"manual crops   : {len(manual)} rows")
    print(f"cards.csv      : {len(cards)} rows")
    print(f"labels         : {len(labels)} crops labelled"
          f"{'' if labels else ' (none yet - B2 not done)'}")
    print(f"splits         : {len(splits)} cards assigned"
          f"{'' if splits else ' (none yet - B5 not done)'}")

    card_by_id = {c["card_id"]: c for c in cards}
    if len(card_by_id) != len(cards):
        fail("cards.csv contains duplicate card_id values")

    # ---- 1. Group crops by card, preserving crop_index order ----
    crops_by_card = defaultdict(list)
    seen_ids = set()
    for row in detections:
        cid = row["crop_id"]
        if cid in seen_ids:
            fail(f"duplicate crop_id in detections.csv: {cid}")
        seen_ids.add(cid)
        crops_by_card[row["card_id"]].append(row)
    for rows in crops_by_card.values():
        rows.sort(key=lambda r: int(r["crop_index"]))

    # Duplicate analysis runs on ACTIVE crops only. A crop the human already marked DROP
    # is not a duplicate problem any more, and a manual crop replacing it would otherwise
    # flag against the very crops it supersedes.
    def is_dropped(row):
        return (labels.get(row["crop_id"], "") or "").upper() == "DROP"

    active_by_card = {
        cid: [r for r in rows if not is_dropped(r)] for cid, rows in crops_by_card.items()
    }

    # A card is settled once every active crop carries an explicit human label - that is
    # the human saying "I looked, this is right". Settled cards stop producing flags, so
    # a card you already fixed does not keep warning on every run.
    settled = {
        cid for cid, rows in active_by_card.items()
        if rows and all(r["crop_id"] in labels for r in rows)
    }

    nested, adjacent = {}, {}
    for cid, rows in active_by_card.items():
        if cid in settled:
            continue
        nested.update(find_nested(rows))
        adjacent.update(find_adjacent(rows))
    adjacent = {k: v for k, v in adjacent.items() if k not in nested}

    # ---- 2. Build manifest rows ----
    manifest = []
    for row in detections:
        card_id = row["card_id"]
        crop_id = row["crop_id"]

        if card_id not in card_by_id:
            fail(f"{crop_id}: card_id {card_id} not present in cards.csv")

        # Identity and quality are independent. The human label says WHOSE signature this
        # is; the B3 gate says whether the image is good enough to train on. The only
        # place they meet is DROP, where the human has retired the crop outright.
        suffix = labels.get(crop_id)
        if suffix and suffix.upper() == "DROP":
            signatory_id = ""
            label_source = "human_joint"
            qc_status, qc_reason = "DROP", "RETIRED_BY_REVIEW"
        else:
            if suffix:
                signatory_id = f"{card_id}_{suffix}"
                label_source = "human_joint"
            else:
                signatory_id = card_id
                label_source = "manual_crop" if crop_id in manual_ids else "auto"
            q = qc.get(crop_id)          # PENDING until compute_qc.py has run
            qc_status = q["qc_status"] if q else "PENDING"
            qc_reason = q["qc_reason"] if q else ""

        # crop file must exist — this is the check that was missing before
        crop_path = BASE_DIR / row["crop_path"]
        if not crop_path.exists():
            fail(f"{crop_id}: crop file missing on disk -> {row['crop_path']}")
        elif not args.skip_checksum:
            actual = md5_of(crop_path)
            if actual != row["checksum"]:
                fail(f"{crop_id}: checksum mismatch - file changed since B0 "
                     f"(expected {row['checksum'][:8]}, got {actual[:8]})")

        if crop_id in nested:
            warn(f"{crop_id}: {nested[crop_id]:.0%} contained in a larger sibling crop "
                 f"- same signature detected twice; propose DROP")
        elif crop_id in adjacent:
            warn(f"{crop_id}: sits {adjacent[crop_id]}px from a sibling on the same line "
                 f"- usually two specimens, occasionally one signature split in two; check")
        elif qc_status != "DROP" and card_id not in settled:
            # Only unsettled, still-active crops are worth flagging. A dropped crop
            # overlapping its replacement is expected, not a problem.
            try:
                if float(row["max_iou_other"]) >= DUPE_IOU_WARN:
                    warn(f"{crop_id}: overlaps a sibling crop at IoU {row['max_iou_other']} "
                         f"- possible duplicate detection")
            except (KeyError, ValueError):
                pass

        manifest.append({
            "crop_id": crop_id,
            "crop_path": row["crop_path"],
            "card_id": card_id,
            "signatory_id": signatory_id,
            "label_source": label_source,
            "split": splits.get(card_id, ""),
            "qc_status": qc_status,
            "qc_reason": qc_reason,
            "width": row["width"],
            "height": row["height"],
            "aspect": row["aspect"],
            "ink_coverage": qc.get(crop_id, {}).get("ink_coverage", ""),
            "red_fraction": qc.get(crop_id, {}).get("red_fraction", ""),
            "border_margin": qc.get(crop_id, {}).get("border_margin", ""),
            "detector_conf": row["detector_conf"],
            "max_iou_other": row["max_iou_other"],
            "bbox_x1": row["bbox_x1"], "bbox_y1": row["bbox_y1"],
            "bbox_x2": row["bbox_x2"], "bbox_y2": row["bbox_y2"],
            "card_width": row["card_width"], "card_height": row["card_height"],
            "checksum": row["checksum"],
            "crop_version": row["crop_version"],
        })

    # ---- 3. Cross-check cards.csv against detections.csv ----
    for card in cards:
        cid = card["card_id"]
        declared = int(card["n_saved"])
        # cards.csv only knows about detector output, so exclude hand-made crops here
        actual = sum(1 for r in crops_by_card.get(cid, []) if r["crop_id"] not in manual_ids)
        if declared != actual:
            fail(f"{cid}: cards.csv says n_saved={declared} but detections.csv has {actual}")

    orphan_cards = set(crops_by_card) - set(card_by_id)
    for cid in sorted(orphan_cards):
        fail(f"{cid}: has crops but no row in cards.csv")

    # ---- 4. Cross-check cards.csv against the source archive ----
    if EXTRACT_DIR is not None:
        n_images = sum(1 for p in EXTRACT_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if n_images != len(cards):
            fail(f"source archive has {n_images} images but cards.csv has {len(cards)} rows")
        else:
            print(f"source archive  : {n_images} images - matches cards.csv")
    else:
        warn("source archive not found; could not confirm cards.csv covers every card")

    # ---- 5. Joint-account review template ----
    # A card needs review if it has enough crops to be a joint account, OR if any of its
    # crops is a nested duplicate that must be dropped.
    # Judged on active crops: once the dropped ones are gone the card may be settled.
    needs_review = {
        cid: rows for cid, rows in active_by_card.items()
        if cid not in settled
        and (len(rows) >= JOINT_REVIEW_MIN
             or any(r["crop_id"] in nested or r["crop_id"] in adjacent for r in rows))
    }
    unlabelled_review = [cid for cid in needs_review
                         if not any(r["crop_id"] in labels for r in needs_review[cid])]

    with open_for_write(REVIEW_CSV) as f:
        w = csv.writer(f)
        w.writerow(["card_id", "crop_id", "crop_path", "bbox_y1", "width", "height",
                    "flags", "proposed_suffix", "signatory_suffix"])
        for cid in sorted(needs_review):
            rows = needs_review[cid]
            proposals = propose_suffixes(rows, nested)
            for r, proposed in zip(rows, proposals):
                flags = []
                if r["crop_id"] in nested:
                    flags.append(f"NESTED_{nested[r['crop_id']]:.2f}")
                if r["crop_id"] in adjacent:
                    flags.append(f"ADJACENT_{adjacent[r['crop_id']]}px")
                w.writerow([cid, r["crop_id"], r["crop_path"], r["bbox_y1"],
                            r["width"], r["height"], ";".join(flags),
                            proposed, labels.get(r["crop_id"], "")])

    # ---- 6. Write manifest ----
    # Only a clean manifest gets the real name. On failure the previous manifest is removed
    # so a later stage cannot silently train on stale labels.
    DATA_DIR.mkdir(exist_ok=True)
    invalid_path = DATA_DIR / "manifest.INVALID.csv"
    out_path = invalid_path if errors else MANIFEST_CSV
    stale = MANIFEST_CSV if errors else invalid_path
    if stale.exists():
        stale.unlink()
    with open_for_write(out_path) as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(manifest)

    # ---- 7. Report ----
    status_counts = Counter(c["status"] for c in cards)
    hist = Counter(len(crops_by_card.get(c["card_id"], [])) for c in cards)

    per_signatory = Counter(r["signatory_id"] for r in manifest if r["signatory_id"])
    pairable = sum(1 for n in per_signatory.values() if n >= 2)
    ok_per_signatory = Counter(r["signatory_id"] for r in manifest
                               if r["signatory_id"] and r["qc_status"] == "OK")
    trainable = sum(1 for n in ok_per_signatory.values() if n >= 2)
    qc_done = any(r["qc_status"] in ("OK", "QUARANTINE") for r in manifest)

    print("\n----- B1 RECONCILIATION -----")
    print(f"cards               : {len(cards)}")
    for status, n in sorted(status_counts.items()):
        print(f"  {status:<18}: {n}")
    print(f"crops in manifest   : {len(manifest)}")
    print(f"signatories         : {len(per_signatory)}")
    print(f"  pairable (>=2 crops): {pairable}")
    print(f"  single-crop         : {len(per_signatory) - pairable}")
    if qc_done:
        qc_counts = Counter(r["qc_status"] for r in manifest)
        print("\nquality gate (B3):")
        for s in ("OK", "QUARANTINE", "DROP", "PENDING"):
            if qc_counts[s]:
                print(f"  {s:<12}: {qc_counts[s]:5d}")
        print(f"  TRAINABLE writers (>=2 OK crops): {trainable}")
    else:
        print("\nquality gate (B3): not run yet - python compute_qc.py")

    if splits:
        card_of_signatory = {r["signatory_id"]: r["card_id"] for r in manifest if r["signatory_id"]}
        split_trainable = Counter()
        for sid, n in ok_per_signatory.items():
            if n >= 2:
                split_trainable[splits.get(card_of_signatory[sid], "")] += 1
        print("\nsplit (B5):")
        for s in ("train", "val", "calibration", "test"):
            if split_trainable[s]:
                print(f"  {s:<12}: {split_trainable[s]:5d} trainable writers")
    else:
        print("\nsplit (B5): not run yet - python make_splits.py")

    # Count ACTIVE crops - a card whose extra crops were dropped is a normal card now.
    active_hist = Counter(len(active_by_card.get(c["card_id"], [])) for c in cards)
    pending = Counter(len(active_by_card[cid]) for cid in needs_review)

    print("\nactive crops per card (dropped crops excluded):")
    for k in sorted(active_hist):
        flag = f"   <-- {pending[k]} still need review" if pending[k] else ""
        print(f"  {k}: {active_hist[k]} cards{flag}")

    if warnings:
        print(f"\n----- {len(warnings)} WARNING(S) -----")
        for m in warnings[:20]:
            print(f"  ! {m}")
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")

    if errors:
        print(f"\n----- {len(errors)} ERROR(S) -----")
        for m in errors[:30]:
            print(f"  X {m}")
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more")
        print(f"\nB1 FAILED. {MANIFEST_CSV.name} was NOT written; "
              f"see {out_path.name} for the rejected rows.")
        sys.exit(1)

    print(f"\nB1 OK -> {MANIFEST_CSV}")
    if unlabelled_review:
        print(f"\nNEXT (B2): {len(unlabelled_review)} card(s) need joint-account labelling.")
        print(f"  1. Open {REVIEW_CSV}")
        print("  2. Look at each crop_path; fill signatory_suffix with A / B / ... (or DROP)")
        print(f"  3. Save the filled rows as {LABELS_CSV} "
              f"(columns: crop_id,signatory_suffix)")
        print("  4. Re-run this script")
    elif needs_review:
        print(f"\nAll {len(needs_review)} multi-crop card(s) are labelled. B2 done.")


if __name__ == "__main__":
    main()
