# Signature Verification — Refined Project Plan

Goal: given a signature on an incoming cheque, compare it to the genuine specimen
signatures on file for that account and output a similarity score, so genuine
signatures pass, forgeries get flagged, and borderline cases go to a human.

The project has **two models / two stages**, and they need **opposite** kinds of images.
Keeping them separate is the single most important thing in this plan.

- **Stage A – Detection:** find + crop the signature. Works best on ORIGINAL images.
- **Stage B – Verification:** compare two cropped signatures. Needs CLEANED images.

---

## Stage 0 — Organize the data (do this first)

1. **Group cards by image dimensions.**
   Same card format usually = same dimensions. Sort the dataset into folders by
   (width x height). Each folder is (mostly) one layout.
   - Benefit 1: for any group with a truly identical layout, we can crop the
     signature by FIXED COORDINATES — no model needed, 100% reliable.
   - Benefit 2: easier to test and split work between us.
   - Caveat: dimensions aren't a perfect proxy for layout. Spot-check each folder.

2. **Split the folders between the two of us** for labeling.

---

## Stage A — Detect & crop signatures

**Rule: run detection on the ORIGINAL color images. Do NOT pre-clean them.**
(We tested this: converting to black-and-white or binarizing BEFORE detection makes
the model miss signatures — in one test it dropped to a single detection at 0.07
confidence. Cleaning belongs in Stage B, on the crops.)

For each dimension-group, pick the cheaper reliable method:

- **Identical layout → fixed-coordinate crop.** Note the pixel box once, batch-crop all.
- **Varied layout → detection model** (Thunderhead YOLOv8 signature model), with:
  - multi-scale detection (run 640/960/1280, merge results) — the base model is small
    and jittery, so merging scales recovers missed signatures
  - a **shape filter**: keep only boxes clearly wider than tall. Signatures are wide;
    stamps/seals are round, so this drops them automatically.

**Better long-term fix (recommended for a real banking use case):**
The borrowed model misses too much on unseen layouts. Instead:
  1. In **Roboflow**, label ~200-300 cards across our different groups (draw a box
     around each real signature; do NOT box stamps).
  2. Export and **fine-tune YOLOv8** (~30-60 min on free Colab/Kaggle GPU).
  3. Use the fine-tuned model to auto-crop the entire remaining dataset.
This is where the manual boxing effort should go — it becomes training data, not
throwaway crops.

> Note on Roboflow augmentation: flip/rotate augmentation there is for training a
> DETECTOR and is acceptable for that. It is NOT for building the signature gallery
> in Stage B (see the warning below).

Output of Stage A: one tight signature crop per signature, named anonymously
(`sig_001.png`, ...). Cropping to signature-only also satisfies the redaction
requirement — names, account numbers, photos are all discarded with the rest of the card.

---

## Stage B — Clean the crops (this is where preprocessing lives)

Apply to the CROPPED signatures only:
- convert to grayscale
- remove background / threshold to isolate the ink
- light denoise / sharpen if needed
- resize every crop to one fixed size (e.g. 155x220)
- straighten (deskew) so the signature sits upright

This gives clean, comparable, same-size signature images.

### ⚠️ Do NOT flip signatures in 4 directions into the database.
- A real signature has ONE correct orientation. Mirrored / upside-down copies are not
  valid signatures and will never appear on a real cheque. Storing them adds noise, not
  "density," and hurts matching.
- "Make more images from one image" (augmentation) is for TRAINING the matching model,
  applied on the fly during training — not stored as database rows.
- If the worry is tilted cheque signatures: DESKEW the incoming signature to upright
  before matching, and (optionally) train with SMALL rotations (±10°). Never mirror/flip.

---

## Stage C — Build the reference database

- Store the **clean, genuine, upright specimen signatures**, each linked to its
  **customer / account ID**. (This card format has 2 signatures per person — keep both;
  more genuine samples per person is good.)
- Recommended: also store each specimen's **embedding** (the numeric "fingerprint" the
  verification model produces), so matching later is a fast vector comparison, not an
  image-by-image scan.

DB row idea: `account_id | specimen_image_path | embedding_vector | date_added`

---

## Stage D — The verification model (matching)

- Use a **Siamese network** (one CNN, run twice) that turns a signature into an embedding.
  Same person → embeddings close; different/forgery → embeddings far apart.
- Because specimen cards only give genuine signatures, **pretrain on a public dataset
  that includes forgeries** (CEDAR, BHSig260, ICDAR SigComp) — e.g. the SigNet approach —
  then fine-tune on our genuine data.

### How matching runs in production
1. Cheque arrives → detect + crop its signature (Stage A)
2. Clean + deskew it (Stage B)
3. Look up that account's stored specimen embeddings (Stage C)
4. Embed the cheque signature, compare distances → similarity score
5. Threshold → **accept / reject / send to human review**

---

## Stage E — Banking-grade evaluation & safety

- Don't let it auto-reject. Set thresholds so borderline cases go to a **human teller**.
- Measure **False Accept Rate** and **False Reject Rate**; report the **Equal Error Rate**.
- Confirm data-handling rules with our supervisor (real customer data — there are
  usually regulatory requirements around storage and access).

---

## Division of work (suggested)
- **Both:** Stage 0 grouping; label our assigned folders in Roboflow.
- **Person 1:** Stage A detection/fine-tuning + cropping pipeline.
- **Person 2:** Stage B cleaning pipeline + Stage C database.
- **Both:** Stage D model + Stage E evaluation.

## One-line summary of the two fixes vs the original plan
1. Preprocess AFTER cropping (for matching), not before detection.
2. Store clean upright specimens in the DB — never flipped/mirrored copies.
