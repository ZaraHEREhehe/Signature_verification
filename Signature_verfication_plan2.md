# Signature Verification — Plan (v3, plain English)

**What this document is.** The working plan for the cheque signature checker. v2 was accurate
but full of jargon. This version says the same things in plain words, and is updated with
everything we actually built and everything the data turned out to be.

Anything marked **DONE** has been built and the numbers are real, not estimates.

---

## 1. What we are building

A service that answers one question:

> A cheque arrived. Does the signature on it match the signature we have on file for this account?

It answers with a **score from 0 to 1** and one of four **decisions**:

| Decision | Meaning |
|---|---|
| **PASS** | Confident match — let the cheque through |
| **REVIEW** | Not sure — send to a human teller |
| **FLAG** | Confident mismatch — hold it |
| **CAN'T TELL** | The image is too poor to judge — send to a human |

That fourth one matters more than it looks. Without it, the model will confidently score a
blank box, a rubber stamp, or a smudge as if it were a signature. See §8.

### The honest version of what we can deliver

We have **no forged signatures at all** — not one. Every signature in our data is genuine.

This means we can teach the model "these two signatures are by different people," but we
cannot teach it "this is a careful forgery of the right person." Those are very different
problems, and the second one is the one that loses banks money.

So at launch this is a **helper for tellers, not a replacement**. It sorts and flags. Humans
still decide anything that isn't obviously fine. Only after months of live use — with real
teller decisions collected as new training data — should it start deciding on its own.

Anyone who promises bank-grade auto-approval from this dataset is guessing.

---

## 2. What our data actually is  **(measured, not assumed)**

We started from scanned Specimen Signature Cards — the cards customers sign when opening an
account. A YOLO/RF-DETR model finds the signatures on each card and cuts them out.

| | Count |
|---|---|
| Source cards | **1,098** |
| Signature crops cut from them | **2,120** |
| Distinct people (signatories) | **1,090** |
| People with 2+ crops | **1,000** |
| **People with 2+ good-quality crops** | **870** |
| Forged signatures | **0** |

**Why 870 is the number that matters.** To teach a model "these two signatures are the same
person," you need at least two examples of that person. 870 people clear that bar after
quality checks. That is our real training set.

### Five things we found by actually looking at the cards

**1. One card is not always one person.** Some are joint accounts. Card
`713020002674701` has four signatures: two by Zafar Mahmood Burni, two by Hamza Zafar Burni.
If we had assumed "one card = one person," we would have been telling the model that two
different people are the same person. That is the single most damaging mistake possible here.

**2. The detector sometimes cut signatures in half, or cut them twice.** On one card, "Zafar"
and "Mahmood" were captured as two separate crops — two halves of one signature. On another,
the same signature was captured twice at different sizes, which would have looked like a free
"matching pair" and made our test scores look better than reality.

**3. Some crops are not signatures at all.** We found a "Munir & Sons" rubber stamp and the
word "VOID" being treated as signatures.

**4. Some boxes clipped the signature.** These look completely normal on their own. You only
catch them by looking at the whole card. One box ended at pixel 389 when the signature ran to
465 — the tail of the name was simply gone.

**5. Crops vary hugely in shape.** From 31 pixels wide to 923. Some are five times wider than
tall, some are taller than wide. This matters for §7.

---

## 3. How the work is organised

Every stage writes files that the next stage reads. One rule governs everything:

> **Machine-generated files are always rebuilt from scratch. Human decisions live in their own
> separate small files and are never overwritten.**

This is why you can re-run any stage safely without destroying hours of manual review work.

```
SS Card Sample Data/          the original scanned cards
        |
        v
   run_inference.py           B0: find & cut signatures
        |
        +--> data/crops/*.png            the cut-out signatures
        +--> data/detections.csv         where each came from
        +--> data/cards.csv              one row per card
        +--> secret/card_lookup.csv      card ID -> real account number (NEVER commit)
        |
        v
   compute_qc.py              B3: measure image quality
        +--> data/qc.csv
        |
   [ human edits ]            B2: data/signatory_labels.csv   who signed what
                              B2: data/manual_crops.csv       boxes to re-cut by hand
        |
   make_splits.py             B5: assign train/val/calibration/test, by card
        +--> data/splits.csv
        |
        v
   build_manifest.py          B1: combine everything + check it
        +--> data/manifest.csv           THE master file
        |
        v
   preprocess_signatures.py   B4: clean every OK crop the same way
        +--> data/clean/*.png            model-ready images
        +--> data/preprocess.csv         what was done to each one
```

> `compute_qc.py` and `make_splits.py` both read `data/manifest.csv` to know which crops and
> cards exist, so `build_manifest.py` has to have run at least once before them - and needs a
> second run afterward to fold their results back in. It is always safe to re-run.

---

## 4. Stage B0 — Cut the signatures out  **DONE**

`run_inference.py`

**What it does.** Runs the detector on all 1,098 cards, cuts out each signature, saves it.

**Five decisions worth knowing:**

- **Saved as PNG, not JPEG.** JPEG compression smears thin lines. Those smears are specific to
  each card, and a model will happily learn "this smear pattern = this customer" instead of
  learning the handwriting.

- **Saved in colour, not grey.** We need colour later to spot red pen marks. Once you convert
  to grey, a purple stamp and a black pen stroke are the same shade and can't be separated.

- **Account numbers are hidden.** Each card gets a scrambled ID like `c_88bc30b0e6e8` instead of
  its account number. Crop filenames use that ID, so no customer account number appears in any
  filename or in any file we'd commit. The real mapping sits in `secret/`, which is git-ignored.

  > **Back up `secret/card_id_secret.txt`.** It is the key that generates those IDs. Lose it and
  > every ID changes, and every piece of manual review work becomes worthless.

- **Crop names are predictable.** `c_88bc30b0e6e8_c00`, `_c01`, numbered by position on the card
  (top to bottom, left to right). Re-running produces identical names, so manual work survives.

- **Nothing fails quietly.** The old script lost 82 crops without anyone noticing. This one
  counts everything at the end and stops if the numbers don't add up.

**Result:** 1,098 cards → 2,120 crops. 11 cards produced nothing.

---

## 5. Stage B1 — Build the master file and check it  **DONE**

`build_manifest.py`

Produces `data/manifest.csv` — one row per crop, and the single source of truth from here on.

**What it checks, and stops on:**
- Every crop file listed actually exists
- Every file's fingerprint (checksum) still matches — catches files changed or corrupted
- No duplicate crop IDs
- Card counts match the source folder exactly
- `cards.csv` and `detections.csv` agree with each other

**If any check fails, it deletes `manifest.csv`** and writes `manifest.INVALID.csv` instead. A
later stage cannot accidentally train on a broken file.

**What it flags for human attention:**
- Cards with 3+ signatures (possible joint account)
- A crop mostly contained inside a bigger crop (same signature cut twice)
- Two crops side by side on one line (sometimes one signature cut in half)

> Worth knowing: the "crop inside another crop" check catches things the standard overlap test
> misses entirely. One pair overlapped by only 24% by the usual measure, but one box was 88%
> swallowed by the other. It was the same signature twice.

---

## 6. Stage B2 — Work out who signed what  **DONE**

Automatic rules cannot tell whether two signatures on a card are one person or two. A human has
to look. `make_review_sheets.py` generates one image per card showing the **whole card** with
every detected box drawn on it.

**The rule for deciding:** read the name written above each signature box. Same name = same
person. Box position is not reliable — one card had two signatures in different rows that were
the same person signing twice.

**25 cards were reviewed by hand.** Results:

| Fixed | How |
|---|---|
| 8 crops re-cut by hand | `data/manual_crops.csv` — you give a box, the tool cuts it with identical settings to the automatic ones |
| 30 crops retired | `data/signatory_labels.csv` marked `DROP` |
| Joint accounts split | Same card, `signatory_id` becomes `..._A` and `..._B` |

Things caught only by looking at full cards: a rubber stamp treated as a signature, the word
"VOID" treated as a signature, and several clipped boxes that looked perfectly fine on their own.

**Result:** 1,000 people with 2+ crops (up from 997).

> **Still open, your call:** two cards have one person signing in two completely different styles
> (Latin script and Urdu). We currently keep one style and drop the other. Keeping both as
> separate entries would give more training pairs and is arguably more correct — pairing a Latin
> signature with an Urdu one teaches the model that two unrelated-looking images are "the same,"
> which is exactly the confusion we're trying to avoid.

---

## 7. Stage B3 — Measure quality, quarantine the bad crops  **DONE**

`compute_qc.py` → `data/qc.csv`, merged into the manifest.

### What we measure on every crop

| Measure | Plain meaning |
|---|---|
| `ink_coverage` | How much of the crop is actual signature ink |
| `raw_coverage` | How much is *any* dark pixel — including form lines, printed labels, pen marks |
| `red_fraction` | How much of the ink is red pen (staff circle signatures in red) |
| `border_margin` | How close the signature comes to the crop edge — near zero means it got cut off |
| `aspect` | Width ÷ height |

### How we find the ink

Cards come on yellow, green, cream and white paper, so a fixed brightness cutoff doesn't work.
Instead we estimate the paper colour at every point and call a pixel "ink" if it is at least 15%
darker than the paper right around it. Then we remove:
- red pen marks (by colour)
- long straight lines — the form's ruled lines and box borders
- small leftover specks — printed labels like "(Block Letters)" and "Will Sign"

> **Why this matters.** Our first attempt skipped the cleanup. The result: 75% of all crops
> measured a border margin of exactly zero, because ruled lines and pen circles reach the crop
> edge. The rule "quarantine if ink touches the border" would have quarantined nearly the entire
> dataset. After cleanup, the median margin is 6% and the measure means something.

### What we cannot do, honestly

**Purple and blue stamps cannot be removed by colour.** We measured this on real crops: the
purple "FORECAST" stamp and the blue "askaribank" stamp both sit in the *same colour range as
ordinary blue pen ink*. No colour rule can remove them without also erasing blue signatures — and
plenty of our signatures are blue.

So `red_fraction` covers red and magenta only. Blue and purple stamps overlapping a signature
remain a known weakness. Crops swamped by one usually get caught by the "too much ink" rule
instead, but not always.

### The quarantine rules

Thresholds were set by measuring all 2,090 crops and then **looking at the crops each rule
catches** — not copied from a template. The raw measurements are stored, so thresholds can be
re-tuned later without recomputing anything.

| Rule | Trigger | Caught |
|---|---|---|
| `TOO_NARROW` | under 80px wide | 50 |
| `TOO_SHORT` | under 40px tall | 20 |
| `TOO_TALL` | wider-than-tall ratio under 0.8 | 33 |
| `TOO_WIDE` | ratio over 6.0 | 0 |
| `LOW_INK` | ink under 4% | 9 |
| `HIGH_INK` | ink over 45% | 55 |
| `RED_HEAVY` | over 30% of ink is red pen | 45 |
| `CUT_OFF` | signature within 0.5% of an edge | 28 |

A crop can trip several rules; all reasons are kept, separated by `;`. 21 crops tripped more
than one.

> Two of v2's thresholds were simply wrong for this data and have been corrected. "Ink under
> 1.5%" caught **zero** crops — the real minimum is 1.9%. And the border rule needed the ink
> cleanup above before it meant anything.

**A nice side effect:** the `LOW_INK` rule automatically caught a crop containing the word
"VOID" — the same kind of junk we'd been finding by hand. It will catch others we never reviewed.

### Result

| | |
|---|---|
| OK | **1,876** |
| Quarantined | **214** (10.2%) |
| Retired by human review | 30 |
| **Trainable people (2+ OK crops)** | **870** |

**Quarantined crops are kept on disk and kept in the manifest.** They are not deleted, because
they are the only honest test set for the live "CAN'T TELL" gate in §8. You cannot know how often
that gate wrongly rejects good images unless you keep the bad ones.

---

## 8. Stage B4 — Clean every crop the same way  **DONE**

`sigproc.py` (the `preprocess()` function) + `preprocess_signatures.py`

This is the most important code in the project, for one reason:

> The cleaning applied when we **enrol** a customer's signature and the cleaning applied when we
> **check** an incoming cheque must be byte-for-byte identical. If they ever drift apart,
> accuracy quietly collapses while everything still looks fine in testing.

So it lives in one file (`sigproc.py`, already started for B3) that every other part imports.

**The steps, in order — the order matters:**

1. **Remove red pen marks.** Must happen while the image is still in colour.
2. **Remove ruled lines and box borders.** Skip this if it would delete more than 15% of the ink —
   some signatures have a long horizontal flourish that looks exactly like a ruled line.
3. **Even out the paper colour, then boost contrast.** Do *not* convert to pure black and white.
   Our scans are poor and on tinted paper; hard black-and-white produces speckle and throws away
   pen pressure, which genuinely helps tell writers apart.
4. **Straighten.** Rotate so the signature sits level — but never by more than 20°, and skip it
   entirely if there's very little ink or the shape is a compact blob. Blind straightening of a
   sparse crop spins it to a random angle.
5. **Trim to the ink**, plus a 6% margin. This removes the varying padding that would otherwise
   leak "which card this came from" into the model.
6. **Resize onto a fixed 256 × 128 canvas**, keeping proportions and padding with white.

> **Why not 224 × 224 square?** Our crops range from 0.44 to 5.5 in width-to-height ratio.
> Forcing everything square stretches a long signature five times more than a compact one, and
> the *stretching* becomes a stronger signal than the handwriting. 256 × 128 matches our actual
> median shape.

**Never mirror or flip images.** Handwriting has a fixed direction; a mirrored signature is not
a valid example of anything.

### What deskewing actually took

Step 4 sounds simple and was not. Two approaches were tried and measurably failed before the
one described above:

1. **PCA on the ink pixels** (find the ink cloud's main axis, rotate it level). On a random
   sample of 200 `OK` crops, its raw angle exceeded 45° for 22 of them - not real handwriting
   slant, just the axis locking onto a loop or flourish instead of the true baseline, especially
   on crops close to square. Clipping those to ±20° didn't fix it, it just hid a wrong answer
   inside the allowed range.
2. **Naive projection-profile search** (try every angle, keep the one that packs ink into the
   tightest horizontal bands - the standard OCR deskew trick) fixed most of that, but its
   histogram used a bin *count* proportional to the rotated image's span. That made the score
   mechanically larger for any rotation that merely shrank the vertical extent - a geometry
   artefact, not evidence of a better angle - and it was caught by testing on a crop that read
   "VOID": already perfectly level, and the code kept rotating it to -20° anyway, every time,
   never +20°. That one-sided pattern is the signature of a mechanical bias, not real signal.

**What actually worked:** the same projection-profile search, but with a *fixed* bin count (so
shrinking span no longer inflates the score by itself), a minimum-improvement margin over doing
nothing, and a check that a result sitting at the ±20° wall is a genuine local peak and not a
trend still climbing past the limit - in which case the crop is left alone rather than forced
into a capped guess. Re-tested on 200 `OK` crops: 74% correctly get zero rotation, only 3% hit
the cap (down from 14% with the naive version), and the "VOID" crop now correctly returns 0°.

### Result

Ran on all 1,876 `OK` crops (~25s, zero failures):

| | |
|---|---|
| Zero rotation | 74.4% |
| Rotation capped at ±20° | 3.2% (checked, genuine local peaks) |
| Line-removal guard tripped | 39.9% |

That last number looks high against the "some signatures" framing in step 2 above, but it
checked out visually: this card layout almost universally prints a ruled line directly under the
signature field, right where a signature's own underline sits, so the guard - correctly -
declines to risk deleting real ink on close to 4 in 10 crops. Worth remembering for §10's
augmentation plan, where fake overlaid lines are already planned at a 10% rate; on this data the
real thing is roughly 4x more common than that.

---

## 9. Stage B5 — Split into training and testing groups  **DONE**

`make_splits.py`

**The rule that must not be broken: split by card, never by individual image.**

If two signatures by the same person land on opposite sides of the split, the test is measuring
memorisation, and scores come out 2–3× better than reality.

Grouping by *card* (not just by person) also matters: two signatures from one card share the same
paper, the same scan, the same stamps. Split them apart and the model can cheat by matching paper
texture instead of handwriting.

| Group | Share | Purpose |
|---|---|---|
| Train | 60% | Teach the model |
| Validation | 12% | Tune settings, decide when to stop |
| **Calibration** | 10% | Set the score thresholds — and nothing else |
| Test | 18% | Touched once, at the very end |

The separate calibration group is not optional. Setting thresholds on the validation data and
then reporting on it gives flattering thresholds; setting them on the test data destroys the test.

Assign groups by hashing the card ID, so adding cards later doesn't reshuffle existing ones.
Implemented as a SHA-256 hash of `card_id` (versioned - see `SPLIT_VERSION` in `make_splits.py`,
bumped only to deliberately reshuffle everything), so re-running the script is a no-op.

> **A statistics problem to plan for now.** An 18% test group gives roughly 155 genuine pairs.
> Each wrong rejection moves the false-reject rate by 0.6%, which is far too coarse to claim
> "under 1%." Fix: run 5-fold cross-validation across the non-training groups for the final
> report, giving ~870 pairs in total. Otherwise the acceptance test in §12 is measuring noise.

### Result

Split 1,087 cards (61.5% / 12.2% / 9.3% / 17.0% vs the 60/12/10/18% targets - close, the
remaining gap is ordinary hash-sampling variance at this card count). Of the 870 trainable
writers:

| Group | Trainable writers |
|---|---|
| Train | 526 |
| Validation | 107 |
| Calibration | 82 |
| Test | 155 |

The test group landed on **exactly** the ~155 pairs estimated above before the split was ever
run - a good sign the arithmetic in this plan matches reality, not just the target percentages.

Verified directly against `manifest.csv`: zero cards have crops split across two different
groups, and every crop that has a card got a split assigned - the invariant the whole stage
exists to guarantee.

---

## 10. Stage C — Teaching the model  **NOT STARTED**

### The idea in plain terms

We don't train a model that recognises "customer #4,521." That would break the moment the bank
opens a new account.

Instead we train a model that turns any signature into a list of 512 numbers — think of it as a
fingerprint. Signatures by the same person get similar fingerprints; different people get
different ones. Adding a new customer then needs no retraining at all: just compute their
fingerprint and store it.

### Where the model comes from

v2 said public signature models "fail on bank data." Half right, and the conclusion was wrong.
They fail if you use them *straight out of the box*. But they are still the best starting point,
and more importantly they are **the only place we can get forged signatures**, which our data
completely lacks.

Three steps:

| Step | Trained on | Teaches it |
|---|---|---|
| 1 | ImageNet (general photos) | Basic shapes: lines, curves, corners |
| 2 | CEDAR + BHSig260 (public, **include forgeries**) | What separates a genuine signature from a careful imitation |
| 3 | Our 870 people | Our paper, our scanners, our pens, our stamps |

BHSig260 is Bengali and Hindi handwriting — closer to our mixed Urdu/Latin signatures than the
Latin-only CEDAR set. Check the licence terms before using either.

### Settings

- **Backbone:** ResNet-18 (a standard image model), starting from ImageNet weights
- **Input:** 1 channel, 128 × 256
- **Output:** 512 numbers, length-normalised so similarity is a simple dot product

**Training method.** Most people reach for "triplet loss" here — show the model an anchor, a
matching signature, and a non-matching one. But that method depends on picking the *hardest*
matching example, and with only 2 signatures per person there is only ever one choice, so that
part does nothing. We combine it with **ArcFace**, a method that learns from every example
directly and gives a stable training signal at this data size.

**Making more out of few examples.** With 2 signatures per person, the model will memorise those
two images unless we vary them:

| Variation | Amount | Why |
|---|---|---|
| Slight rotation | ±8° | v2 said ±15°, too much — we already straighten in B4, and slant is genuinely part of a person's handwriting |
| Elastic warping | mild | **The important one.** Fakes the natural variation between two signings, which 2 samples can't teach |
| Stroke thickness | ±1 pixel | Different pens, different pressure |
| Fake stamp/line over the top | 10% of samples | We *know* stamps overlap signatures in this data |
| Brightness, blur, paper colour swap | mild | Different scanners, different card stock |
| **Mirroring** | **never** | Handwriting has a fixed direction |

---

## 11. Stage D — Turning a score into a decision  **NOT STARTED**

### Comparing against several stored signatures

An account has 1–4 signatures on file. **Take the best match, not the average.** One bad stored
signature would drag an average down and cause false rejections. Log every individual score.

### Adjusting for people who sign inconsistently

Some people sign identically every time; others vary a lot. A score of 0.72 therefore means
different things for different customers, and one fixed threshold is guaranteed to be wrong for a
large slice of them.

Fix: for each stored signature, precompute how similar it looks to ~200 unrelated signatures.
Then judge an incoming score relative to *that person's* normal spread, not an absolute number.
This is standard practice in fingerprint and voice systems and costs nothing at run time.

### Turning the score into a real probability

A raw similarity number is not a probability and must never be shown to a teller as one. We fit a
conversion using the calibration group from §9, then check it: when the system says "80% likely
genuine," it should be right about 80% of the time.

### The thresholds

> v2 used 0.80 and 0.50. **Those numbers were invented.** They have no basis and aren't even in
> the right units once the adjustments above are applied.

Set them from the calibration group against a risk budget agreed with the bank:
- Upper threshold: the point where wrongly accepting a forgery stays under the agreed rate,
  measured against the hardest fakes we have
- Lower threshold: the point where wrongly rejecting genuine signatures stays under ~1%

**Expect 30–50% of cheques to land in the middle "send to a human" band at launch.** That is the
honest cost of having no forgeries. It narrows as teller decisions accumulate. A narrow band on
day one would mean the thresholds were fitted to easy cases.

Thresholds live in a config file, versioned with the model — never hard-coded.

### When the system must refuse to answer

A model has no way to say "that isn't a signature." It will return a confident score for a blank
box. The fix is an explicit refusal path, not a better model.

Return **CAN'T TELL**, with no score, when:
- The detector found nothing, or found it with low confidence
- The crop fails the B3 quality gate
- The image doesn't resemble anything in the training data
- The account has no stored signatures matching the current model version

A refusal is a correct answer. A made-up score is not. Track the refusal rate — if it goes above
about 10%, fix the scanning, not the gate.

---

## 12. Checking whether it actually works  **NOT STARTED**

Run once, at the end, on the test group.

**Always report two numbers, never one:**

| Against | What it tells you |
|---|---|
| Random other people's signatures | The flattering number |
| Skilled forgeries | The number to plan around |

Expect roughly **3–8%** error against random signatures and **15–25%** against skilled forgeries.
A report quoting only the first is wrong by about 4× in the direction that gets a bank defrauded.

Also report: confidence intervals (with ~155 test pairs, a 5% error rate carries roughly ±2% —
quoting a bare number overstates what we know), how often the system refuses to answer, and
results broken down by crop size, stamp presence and paper colour. A model that's fine on average
and useless on small crops is not deployable.

### The gap none of this closes

> **The highest-value thing anyone can do on this project:** take 50 signatures from the data, ask
> 8–10 staff to copy each one by hand while looking at the original, on the same card stock,
> through the same scanner. That's ~400–500 skilled forgeries for about two hours per person.
>
> **Use them only for testing. Never train on them.**

Until that exists, every skilled-forgery number in any report is an estimate and must be labelled
as one.

---

## 13. Running it as a service  **NOT STARTED**

```
POST /v1/verify   -> { decision, probability, matched_signatory, quality info, versions }
POST /v1/enroll   -> add a customer's signature
GET  /v1/health   -> model loaded, database reachable, versions
```

**Rules that are not negotiable:**

- **Same input, same output, every time.** Every response records which model, which cleaning
  code, and which thresholds produced it.
- **Fingerprints from different model versions are not comparable.** They are unrelated sets of
  numbers. Any model change requires recomputing the fingerprints for *every* stored signature
  before switching over. Budget for this; it will bite at the first upgrade.
- **Log everything.** Every request, every individual score, the decision, and what the teller
  ultimately decided. That log is both a regulatory requirement and the source of the forgery
  examples we currently lack.
- **A stored fingerprint is still biometric personal data.** It is not anonymous just because it
  is a list of numbers. Encrypt it; restrict access.
- **Never fail open.** Any error, timeout or version mismatch returns CAN'T TELL and goes to a
  human. Never PASS.
- **Run in shadow mode for at least 3 months** — predicting alongside the existing manual process,
  acting on nothing — before any automatic decision is switched on.

---

## 14. Where we are

| Stage | | Status |
|---|---|---|
| B0 | Cut signatures out | **DONE** — 1,098 cards → 2,120 crops |
| B1 | Master file + checks | **DONE** — all files verified |
| B2 | Who signed what | **DONE** — 25 cards reviewed, 8 re-cut, 30 retired |
| B3 | Quality gate | **DONE** — 1,876 OK, 214 quarantined, **870 trainable people** |
| B4 | Clean every crop | **DONE** — 74% zero rotation, 3% capped, 40% line-guard tripped |
| B5 | Train/test split | **DONE** — 526 / 107 / 82 / 155 trainable writers (train/val/cal/test) |
| C | Train the model | Not started — starting next |
| D | Scores and thresholds | Not started |
| — | Evaluation | Not started |
| — | Service | Not started |
| — | **Collect skilled forgeries** | Not started — **start this early, it runs in parallel** |

### Commands

```
python run_inference.py          # B0  re-cut everything (slow, rarely needed)
python make_manual_crops.py      # B2  cut hand-specified boxes
python make_review_sheets.py     # B2  make card images for human review
python compute_qc.py             # B3  measure quality        (--report for distributions)
python make_splits.py            # B5  assign train/val/calibration/test, by card
python build_manifest.py         # B1  rebuild and verify the master file
python preprocess_signatures.py  # B4  clean every OK crop    (--report for stats, --sample N)
```

`build_manifest.py` is safe to run any time and re-checks everything. Run it again after B2, B3
or B5 produce new input files, so their results get folded into `manifest.csv` - `qc.csv` and
`splits.csv` only take effect once `build_manifest.py` has read them in.

---

## Appendix — Where this plan changed, and why

| Was | Now | Why |
|---|---|---|
| One card = one person | Verified per card; joint accounts split | Found a card with two different signatories |
| Save crops as JPEG | PNG | JPEG smears thin strokes; the smear becomes a fake identity cue |
| Convert to grey early | Keep colour until red is removed | Grey makes stamps and ink identical |
| Account number as the ID | Scrambled ID, real number in `secret/` | Undoes the anonymisation we'd already done |
| Public models are useless | They're the only source of forgeries | We have zero forgeries |
| Convert to black and white | Even out paper colour, keep greys | B&W on tinted scans speckles and loses pen pressure |
| Resize to 224×224 square | 256×128, proportions kept | Crops range 0.44–5.5 in shape; squashing outweighs handwriting |
| Rotate ±15° in training | ±8°, plus elastic warping | We already straighten; slant is part of identity |
| Split unspecified | By card, with a separate calibration group | Image-level splits inflate results 2–3× |
| Thresholds 0.80 / 0.50 | Derived from calibration data | The old numbers were invented |
| Quarantine if ink under 1.5% | Under 4% | 1.5% caught zero crops; real minimum is 1.9% |
| Quarantine if ink touches border | Measure after removing lines and pen marks | Without cleanup, 75% of crops looked clipped |
| Stamp removal by colour | Red only; blue/purple stamps declared unsolved | Measured: purple stamps share blue ink's colour range |
| Deskew via PCA on ink pixels | Deskew via fixed-bin projection-profile search, capped ±20° | PCA's raw angle exceeded 45° on 22 of 200 sampled crops - loops and flourishes, not real slant |
| (mid-build) span-scaled histogram bins | Fixed bin count + minimum-improvement margin + boundary check | Span-scaled bins mechanically favoured more rotation regardless of correctness - caught by a level "VOID" crop being rotated to -20° every time |
| Report one error rate | Two, plus confidence intervals | Random-signature error understates forgery risk ~4× |
| Auto-decide from day one | Triage first; auto-decisions after 3 months shadow | The data cannot support it yet |
