# Bank-Grade Signature Verification Microservice — Production Blueprint (v2, audited)

> **Status of this document.** v1 of this plan was written before anyone looked at what
> `cropped_signatures/` actually contains. This revision is written *after* a full audit of the
> 2,099 crops and `mapping.csv`. Every number in §2 was measured, not assumed. Sections that
> changed materially from v1 are marked **[CHANGED]**, and the reasoning is given so the change
> can be argued with rather than just accepted.

---

## 1. Objective & Honest Scope

**Goal.** Given a cheque image, extract the signature, normalise it, compare it against the
enrolled specimen signatures for that account, and return a **calibrated similarity score**
plus a **decision band** (auto-pass / teller-review / auto-flag).

**[CHANGED] Honest scope statement.** v1 implied this system can auto-pass and auto-reject
cheques from day one. With the dataset we actually have — no forgeries of any kind, ~2 genuine
specimens per customer — that is not achievable and claiming it would be the single most
dangerous thing in this project. The correct launch posture is:

| Posture | When |
|---|---|
| **Decision support / triage.** Model ranks and flags; tellers decide everything in the middle and low bands. Auto-pass only at a very conservative threshold. | Launch (v1.0) |
| **Auto-pass + auto-flag with a narrow review band.** | Only after ≥3 months of shadow-mode data with teller labels, and only after a real skilled-forgery test set exists. |

Everything below is built so that the second posture is *reachable*, not so that we can pretend
we are already there.

**The Golden Rule (unchanged, still true).** Stage A (detection) runs on **original colour**
images. Stage B (verification preprocessing) runs on **cropped signatures only**. Never
binarise before detection; never feed a full card to the verifier.

---

## 2. [NEW] Dataset Reality — Measured, Not Assumed

Everything in this section was measured directly from `cropped_signatures/` and `mapping.csv`.
**Read this before writing any training code.** It is the binding constraint on the whole
project.

### 2.1 What we have

| Quantity | Value |
|---|---|
| Source specimen cards processed (rows in `mapping.csv`) | **1,137** |
| Crop filenames referenced by `mapping.csv` | **2,180** |
| Crop files actually present on disk | **2,099** (2,077 `.jpg` + 22 `.png`) |
| Referenced but **missing on disk** | **82** |
| On disk but **not referenced** in mapping | **1** (`sig_0188`) |
| Forgeries of any kind | **0** |
| Skilled forgeries | **0** |

### 2.2 Signatures per card (this is the identity signal)

| Crops on card | Cards | Interpretation |
|---|---|---|
| 0 | 10 | Detector found nothing — card lost |
| 1 | 92 | No genuine pair obtainable from this card alone |
| 2 | **1,020** | The workhorse. One genuine pair each. |
| 3 | 12 | **Suspect — likely joint account (2 signatories)** |
| 4 | 3 | **Suspect — verified joint account in at least one case** |

### 2.3 Crop geometry

| Metric | Min | Median | Max |
|---|---|---|---|
| Width (px) | 31 | 205 | 923 |
| Height (px) | 18 | 115 | 735 |
| Aspect ratio (W/H) | 0.44 | 1.74 | 5.50 |

- 134 crops are **taller than wide** (AR < 1) — these mostly bypassed the Stage-A shape filter
  and are likely partial/bad crops.
- 25 crops are **< 60 px wide**; 42 are **< 40 px high**. These carry almost no stroke
  information after downsampling and must be quarantined, not trained on.

### 2.4 The five findings that change the plan

**Finding 1 — "one card = one person" is FALSE for multi-crop cards. [BLOCKING]**

Card `713020002674701.jpg` produced `sig_1484…sig_1487`. Visual inspection: 1484 and 1485 are
two specimens of signatory **A**; 1486 and 1487 are two specimens of a clearly **different**
signatory **B**. It is a joint account.

If we naively label "card = identity", we generate positive pairs (1484, 1486) that assert *two
different people are the same person*. Triplet/ArcFace training is extremely sensitive to this;
a few hundred such pairs will visibly flatten the embedding space. All 15 cards with ≥3 crops
must be manually sub-labelled or dropped before training. This is 15 cards — 20 minutes of work
— and skipping it silently poisons the metric.

Two-crop cards were spot-checked (`sig_0001/0002`, `sig_0011/0012`, `sig_0899/0900`,
`sig_2099/2100`) and in every case were two genuine specimens of the same person. That is the
expected SS-card layout (two specimen boxes per signatory). **But this is a spot check, not a
proof** — see §3.3 for the automated label-cleaning loop that catches the rest.

**Finding 2 — `mapping.csv` is out of sync with disk.**

82 referenced crops do not exist; 1 crop exists unreferenced; the extension is inconsistent
(`.jpg` vs `.png`). Any dataset loader that trusts `mapping.csv` blindly will crash mid-epoch or,
worse, silently drop one member of a pair and train on a broken positive. The manifest must be
rebuilt and validated (§3.1).

**Finding 3 — the crops are saved as JPEG. [CHANGED]**

`run_inference.py` writes `.jpg`. Signature strokes are thin, high-contrast edges — exactly the
structure JPEG's DCT quantisation destroys, producing ringing/mosquito artifacts along every
stroke. Those artifacts are *card-specific noise* that a metric-learning model will happily latch
onto as identity. **Re-crop to PNG.** This is lossless and costs only disk.

**Finding 4 — crops contain non-signature content.**

Observed in the samples: ruled form lines, form borders, printed field labels ("Block Le…",
"…l Sign"), and **purple/red bank stamps overprinted across the signature** (`sig_1484`,
`sig_1487` — the "FORECAST" stamp). Some crops are handwritten *printed names* rather than
cursive signatures (`sig_2099/2100` "Azizullah", `sig_2101` "Haider Ali").

Consequences: (a) preprocessing must actively remove stamps and rules, and stamp removal is only
possible **in colour**, before grayscale conversion; (b) printed-name "signatures" are trivially
forgeable and should be flagged to the bank as a policy risk, though they remain valid identity
targets for the model.

**Finding 5 — source cards are no longer on disk.**

`SS Card Sample Data.zip` and `SS_Card_Sample_Data/` are absent from the working directory. They
are required for the PNG re-crop (Finding 3), the 15 joint-account resolutions (Finding 1), and
the recovery of the 82 missing crops. **Locate and restore them before Stage B.** Also note
`run_inference.py` keys its mapping dict on `img_path.name`, not the full path — if the archive
contains repeated filenames across subfolders, those rows silently overwrite each other. Fix to
key on the relative path.

### 2.5 What this dataset can and cannot buy us

| Can | Cannot |
|---|---|
| Learn a writer-independent signature embedding (~1,000 writers is a workable scale) | Learn what a *skilled forgery* looks like — we have none |
| Measure **random-forgery** FAR/FRR/EER honestly | Measure **skilled-forgery** FAR — any such number would be invented |
| Support enrolment of new accounts with zero retraining | Justify auto-pass thresholds without a real forgery test set |

**The one number to internalise:** random-forgery EER on this kind of data typically lands
around **3–8%**, while skilled-forgery EER for the same model typically lands around **15–25%**.
A report that quotes only the first number is off by roughly 4× in the direction that gets a
bank defrauded. §7 makes reporting both mandatory.

---

## 3. Stage B — Data Preparation & Label Hygiene **[HEAVILY CHANGED]**

v1 had preprocessing as four lines. It is the highest-leverage code in the project and it needs
to be specified precisely, because **enrolment and verification must apply byte-identical
preprocessing** — any divergence silently destroys accuracy in production while looking fine in
the lab.

### 3.1 B0 — Rebuild the manifest (do this first)

Produce `data/manifest.csv` with one row per **crop**, not per card:

```text
crop_id, crop_path, card_id, signatory_id, split, qc_status, qc_reason, width, height, aspect
```

Build rules:
1. Re-run cropping from the restored source cards, **writing PNG**, keying the mapping on the
   source file's path relative to the archive root.
2. Assert every referenced crop exists. Fail loudly on any mismatch — never skip silently.
3. `signatory_id` defaults to `card_id`. For the 15 cards with ≥3 crops, a human sets it
   explicitly (`<card>_A`, `<card>_B`). Cards that cannot be resolved get `qc_status=DROP`.
4. `qc_status ∈ {OK, QUARANTINE, DROP}` per §3.2.

### 3.2 B1 — Quality control gate

Run before training **and** at inference (the same function, imported from the same module —
this is what makes the production quality gate in §6.4 trustworthy).

Quarantine a crop if any hold:
- width < 80 px or height < 40 px (after re-crop with padding)
- aspect ratio < 0.8 or > 6.0
- ink coverage < 1.5% or > 45% of the crop area (blank box / solid stamp blob)
- ink centroid within 8% of any crop border (signature is cut off)
- estimated stamp-pixel fraction > 30% (§3.3 step 2)

Quarantined crops are excluded from training pairs but **retained** — they become the test set
for the production quality gate, which is the only way to know the gate's false-quarantine rate.

### 3.3 B2 — The preprocessing chain (exact order matters)

Run **in colour first**, because two of these steps are impossible after grayscale conversion.

1. **Stamp / coloured-ink suppression (colour, before anything else).**
   Convert to HSV. Bank stamps here are red/magenta/purple; pen ink is blue or black. Build a
   mask for hue in the red-magenta band with moderate saturation, and inpaint or whiten those
   pixels. Preserve blue-ink pixels — many genuine signatures are blue. Record the masked
   fraction; it feeds the QC gate.
   *Why it must be first:* after grayscale, a purple stamp and a black stroke are the same value.

2. **Rule-line and form-border removal.**
   Morphological opening with a long horizontal kernel (~ 0.6 × crop width, 1 px tall) isolates
   ruled lines; subtract them, then inpaint. Repeat with a vertical kernel for form borders.
   Guard: if removal deletes > 15% of ink, skip it — the "line" was part of the signature (many
   signatures have a long horizontal flourish; see `sig_0001`).

3. **Grayscale + background normalisation. [CHANGED]**
   v1 said "adaptive thresholding / binarisation". **Do not hard-binarise.** These are low-quality
   scans on tinted paper (green, yellow, cream cards observed); adaptive thresholding on them
   produces heavy speckle, and binarisation throws away pen-pressure and stroke-density
   information that is genuinely discriminative between writers.
   Instead: estimate the background with a large-kernel median blur, divide the image by it
   (flat-field correction), then apply CLAHE. Result: near-white background, full-grayscale
   strokes, no speckle.
   Keep an OTSU binary mask as a *derived* product used only for deskew and ink statistics — not
   as the model input.

4. **Deskew (guarded). [CHANGED]**
   Compute the minimum-area rectangle of the ink mask; take its angle.
   Guards v1 lacked, all of which matter on sparse crops: clamp the correction to **±20°**;
   skip entirely if ink coverage < 3% or if the minAreaRect aspect is < 1.3 (a compact blob has
   no meaningful baseline and blind deskew will rotate it arbitrarily). Rotate with white fill.

5. **Tight re-crop to ink + fixed padding.**
   Bounding box of the ink mask, plus 6% margin. This removes the variable Stage-A padding that
   otherwise leaks card-layout information into the embedding.

6. **Aspect-preserving resize onto a fixed canvas. [CHANGED]**
   v1 said resize to 224×224. Measured aspect ratios run 0.44 → 5.50 with a median of 1.74;
   forcing everything to a square stretches a 5:1 signature by 5× horizontally relative to a 1:1
   one, and *aspect distortion becomes a stronger signal than handwriting*.
   Use a **256 × 128** canvas (W×H, matching the median AR of ~1.74 closely enough): scale the
   longest side to fit, centre on the ink centroid, pad with white.
   Store the original aspect ratio as metadata — never as a model feature.

7. **Normalise** to the backbone's expected mean/std. Invert if needed so ink is high-value on a
   zero background (helps convergence).

**Do not** flip horizontally or vertically, ever — v1 is right about this and it stays.

### 3.4 B3 — Label cleaning loop **[NEW]**

Finding 1 says some "positive" pairs are actually two different people. Spot checks cannot find
them all. Automated procedure, run once after the first training round:

1. Train the model normally (Stage D) on the raw card-derived labels.
2. Embed every crop; compute the distance within every positive pair.
3. Sort pairs by distance descending. The top ~3% (~30 pairs) are candidates: either a mislabelled
   joint account, or a genuinely high-variance writer.
4. A human reviews those ~30 pairs side by side and marks each `same` or `different`.
5. Update `signatory_id`, retrain.

Cost: about an hour of human time. Benefit: removes the single largest source of label noise.
Do not skip this because the model "already trained fine" — a model trained on contradictory
positives converges perfectly happily to a worse embedding.

### 3.5 B4 — Splits **[CHANGED — this is a correctness issue, not a preference]**

**Split by signatory, never by image.** If `sig_0001` lands in train and `sig_0002` (same person)
in test, the test EER is measuring memorisation and will read 2–3× better than reality.

| Split | Signatories | Purpose |
|---|---|---|
| Train | ~700 | Gradient updates |
| Val | ~150 | Early stopping, hyperparameters |
| Calibration | ~100 | **Fit the score→probability map and thresholds. Nothing else.** |
| Test | ~187 | Touched once, at the end, for the final report |

A separate **calibration** split is not optional. Fitting thresholds on val and reporting on val
produces optimistic thresholds; fitting them on test invalidates the test. Splits are written
into `manifest.csv` with a fixed seed and committed.

---

## 4. Stage C — Reference Database Architecture

Schema **[CHANGED — v1's four columns are not operationally sufficient]**:

```text
account_id
signatory_id            -- joint accounts have several; a cheque may need any-of / all-of logic
specimen_id
crop_path               -- PNG, access-controlled
embedding               -- float32[512], L2-normalised
embedding_model_version -- e.g. "sigver-resnet18-v1.3"
preproc_version         -- e.g. "prep-v2.1"
qc_status
enrolled_at
enrolled_by
```

**The two operational rules v1 omitted:**

1. **Embedding version pinning.** Embeddings from model v1.3 are not comparable to embeddings
   from v1.4 — the vector spaces are unrelated. A query must only be compared against references
   carrying the *same* `embedding_model_version` **and** `preproc_version`. Any model change
   requires a **full re-embed of the entire reference database** before cutover. Budget for this;
   plan a dual-write window where both versions are stored so rollback is possible.
2. **Enrolment uses the identical preprocessing path as verification**, imported from one module.
   The most common silent failure in deployed verification systems is enrolment and query drifting
   apart.

**Joint accounts:** a cheque signature is compared against all signatories on the account, and the
best match wins — with the matched `signatory_id` recorded in the audit log. Whether the bank
requires *all* signatories for a given cheque is a business rule that lives above this service.

---

## 5. Stage D — The Verification Model **[HEAVILY CHANGED]**

### 5.1 Correcting v1's premise about public models

v1 said public models "fail on commercial bank data due to domain gap", and concluded we should
train from ImageNet on bank data only. The first half is right, the conclusion is wrong.

Public signature models fail **zero-shot** on this data. They are nonetheless the best available
**initialisation**, and with ~1,000 writers × 2 samples we cannot afford to refuse a warm start.
More importantly, public datasets are the only place we can get **skilled forgeries** — which is
the exact thing our data lacks. Refusing them means never learning the concept of a forgery at all.

### 5.2 The transfer ladder

| Step | Data | Purpose |
|---|---|---|
| 1 | ImageNet weights | Generic edges, curves, junctions |
| 2 | **CEDAR + BHSig260** (writer-independent pretrain, genuine **and skilled forgeries**) | Teach "what distinguishes a genuine from a skilled imitation" — the concept our own data cannot supply. BHSig260 (Bengali/Hindi) is a closer script-family match to the mixed Urdu/Latin signatures here than CEDAR's Latin-only set. Check licensing before use; GPDS requires a signed agreement. |
| 3 | **Our 1,137 cards** | Domain adaptation: our paper stock, our scanners, our ink, our stamps |

Steps 2 and 3 use identical preprocessing (§3.3) so the domain shift the model sees is the real
one, not a preprocessing artifact.

### 5.3 Architecture

- **Backbone:** ResNet-18, ImageNet-initialised. Adequate for ~1,000 writers; ResNet-34 is worth
  one comparison run but will likely overfit here.
- **Input:** 1×128×256 grayscale. Adapt `conv1` by **summing** the three RGB kernels into one
  channel (not averaging — summing preserves activation scale).
- **Head:** global average pool → BNNeck → 512-d embedding → **L2-normalise**.
  BNNeck (batch-norm between the triplet feature and the classification feature) is standard in
  re-identification and matters when combining a metric loss with a classification loss.
- **Output:** L2-normalised 512-d vector. Cosine similarity = dot product.

### 5.4 Loss **[CHANGED — v1's plain triplet loss is fragile at K=2]**

With exactly 2 samples per writer, each anchor has exactly **one** possible positive. Online
hard-positive mining therefore does nothing, and plain batch-hard triplet becomes noisy.

Use a **combined objective**:

```
L = L_ArcFace(writer classification over training writers)
  + λ · L_BatchHardTriplet(margin = 0.2 on normalised embeddings)      λ ≈ 1.0
```

- **ArcFace** (scale 30, margin 0.2 — lower than the face-recognition default of 0.5, because
  2 samples/class cannot support an aggressive margin) provides a dense, stable gradient from
  every sample. It is what makes ~1,000 classes × 2 trainable at all.
- **Batch-hard triplet** shapes the metric that we actually deploy (cosine distance), which
  ArcFace alone does not directly optimise.
- **Sampling:** P×K with **K = 2** (both specimens of a writer), P = 32 → batch 64. Writers with
  only one usable crop supply their second view via augmentation, and are excluded from triplet
  loss (they still contribute to ArcFace).

### 5.5 Augmentation **[EXPANDED]**

Applied in the data loader only, never to stored references.

| Augmentation | Range | Why |
|---|---|---|
| Rotation | **±8°** | v1 said ±15°. After deskew (§3.3 step 4), residual tilt is small; ±15° teaches invariance to rotations that no longer occur and blurs genuine slant, which *is* writer-discriminative. |
| Affine shear / scale | ±5° shear, 0.9–1.1 scale | Natural writing variation |
| **Elastic / thin-plate-spline warp** | mild | **The most important one.** Simulates intra-writer variability, which is exactly what 2 samples per writer cannot teach. Without it the model overfits to two specific instances. |
| Stroke morphology | dilate/erode 1 px | Pen width, pressure, scanner gain |
| **Synthetic stamp / line occlusion** | random coloured blob or line across the signature, ~10% of samples | Directly mirrors the observed FORECAST-stamp overlays; makes the model robust to partial occlusion |
| Brightness / contrast / gaussian blur / JPEG-quality noise | mild | Scanner and pipeline variability |
| Background texture swap | tinted paper textures from the dataset itself | Cards are green/yellow/cream; prevents paper colour becoming an identity cue |
| Random erasing | ≤ 8% area | Regularisation |
| **Flips** | **NEVER** | Signatures have a fixed chirality |

### 5.6 Training schedule

AdamW, lr 3e-4 (head) / 3e-5 (backbone), cosine decay, 5-epoch warmup, weight decay 5e-4,
batch 64, ~60–80 epochs with early stopping on **val EER** (not val loss — loss and EER decouple
in metric learning). AMP on. Fixed seeds. Log everything to a run tracker; every reported number
must be traceable to a commit hash and a config file.

---

## 6. Stage E — Scoring, Calibration & Anti-Hallucination **[MOSTLY NEW]**

This section addresses the requirement that the service produce a trustworthy similarity index
rather than a confident-looking number. Raw cosine similarity is **not** a probability and must
never be shown to a teller as one.

### 6.1 Multi-reference aggregation

An account has 1–4 reference specimens. **[CHANGED]** Do not average all of them: one bad
reference (a stamped or clipped specimen) drags the score down and manufactures false rejects.

Use `score = max(cosine(query, ref_i))`, and when ≥3 references exist, `mean(top-2)` for
stability. Log every individual reference score in the audit record.

### 6.2 Cohort score normalisation (s-norm) **[NEW — significant accuracy win]**

Some people sign consistently; some do not. A raw score of 0.72 means different things for
different customers, so a single global threshold is guaranteed to be wrong for a large slice of
the population.

Maintain a fixed **impostor cohort** of ~200 embeddings sampled from unrelated training
signatories. At enrolment, for each reference, precompute the mean and std of its similarity to
the cohort. At verification:

```
z = (raw_score − cohort_mean_for_that_reference) / cohort_std_for_that_reference
```

Threshold on `z`, not on the raw score. This is standard practice in biometric verification and
typically buys a meaningful EER reduction for free at inference time. Cohort statistics are stored
alongside the reference and versioned with the model.

### 6.3 Calibration: score → probability **[NEW]**

Fit **isotonic regression** (fallback: Platt/logistic if the calibration split is too small) on
the **calibration split only** (§3.5), mapping normalised score → `P(genuine)`.

Validate calibration with a reliability diagram and **Expected Calibration Error**; require
ECE < 0.05. Only the calibrated probability is exposed in the API. Recalibrate whenever the
model, preprocessing, or scanner fleet changes.

### 6.4 The quality gate — the actual anti-hallucination mechanism **[NEW]**

A model will return a confident 0.83 for a blank box, a stamp, or a printed name, because it has
no way to say "that is not a signature". The fix is an explicit refusal path, not a better model:

Return **`INSUFFICIENT_QUALITY`** with **no score at all** — routed straight to a teller — when
any of the following hold:
- Stage-A detector confidence below threshold, or no signature detected
- The §3.2 QC gate quarantines the crop
- Stamp-masked fraction > 30%
- Embedding is an outlier w.r.t. the training manifold (distance to its k-th nearest training
  embedding above the 99.5th percentile) → the input is out-of-distribution
- The account has zero references with a matching `embedding_model_version`

A refusal is a correct answer. A fabricated score is not. Track the refusal rate as a first-class
metric — if it exceeds ~10%, the fix is upstream (detection/scanning), not a looser gate.

### 6.5 Decision bands **[CHANGED — v1's 0.80 / 0.50 were invented]**

Fixed thresholds of 0.80 and 0.50 have no basis; they are pre-calibration cosine values pulled
from the air, and after s-norm and isotonic calibration they are not even in the right units.

Derive thresholds from the calibration split against a **risk budget agreed with the bank**:

- `t_high` = the lowest threshold achieving **FAR ≤ 0.1%** measured on the *hardest available
  forgery proxy* (skilled forgeries from the public test set + hard-negative mined pairs — never
  random impostors).
- `t_low` = the highest threshold achieving **FRR ≤ 1%** on genuine pairs.

| Band | Action |
|---|---|
| `P(genuine) ≥ t_high` | Auto-pass |
| `t_low < P < t_high` | Teller review |
| `P ≤ t_low` | Auto-flag |
| Quality gate tripped | Teller review, no score shown |

**Set expectations now:** with this dataset the review band will initially be wide — plan for
**30–50%** of cheques routed to a human at launch. That is the honest cost of not having
forgeries, and it narrows as teller decisions accumulate as labels (§8). A narrow band on day one
would mean the thresholds were fitted to random forgeries, i.e. to a fiction.

Thresholds live in **config, not code**, are versioned with the model, and are re-derived on every
model change.

---

## 7. Evaluation Protocol **[EXPANDED]**

Run once, on the untouched test split, at the end.

### 7.1 Metrics — all of them, always

- **EER**, **FAR @ FRR = 1%**, **FRR @ FAR = 0.1%**, full **DET curve**
- Reported **separately** for:
  - **Random forgeries** (impostor = a different writer's genuine signature) — the optimistic number
  - **Skilled-forgery proxy** (public skilled forgeries + hardest-mined negatives) — the number to plan against
- **95% bootstrap confidence intervals** (2,000 resamples). With ~187 test signatories, an EER of
  5% carries roughly ±2% — quoting a bare point estimate to a bank risk committee overstates what
  we know.
- **Calibration:** reliability diagram + ECE
- **Quality gate:** refusal rate, and FRR/FAR among accepted samples
- **Slice metrics:** by crop size band, stamp presence, paper colour, printed-name vs cursive.
  A model that is fine on average and terrible on small crops is not deployable — 25 crops in this
  dataset are under 60 px wide.

### 7.2 Acceptance gates (go / no-go)

| Gate | Target | If missed |
|---|---|---|
| Random-forgery EER | ≤ 6% | Model or preprocessing bug — do not proceed |
| Skilled-proxy EER | ≤ 20% | Expected; widen the review band, do not tune thresholds to hide it |
| ECE | ≤ 0.05 | Refit calibration |
| Quality-gate refusal rate | ≤ 10% | Fix Stage A / scanning, not the gate |
| Train/test writer overlap | **exactly 0** | Stop. Rebuild splits. Every prior number is void. |

### 7.3 The gap this protocol cannot close **[ACTION REQUIRED]**

No amount of protocol substitutes for real skilled forgeries on real bank paper. The highest-ROI
action in this entire project:

> **Collect an in-house skilled-forgery test set.** Take 50 signatures from the dataset, ask
> 8–10 staff to imitate each while looking at the original, on the same card stock, scanned on the
> same scanner. That is roughly 400–500 skilled forgeries for about two hours of effort per person.
> **Use it strictly as a test set — never train on it.**

Until that exists, every skilled-forgery number in the report is a proxy and must be labelled as
one in the report itself.

---

## 8. Stage F — Microservice Engineering & Operations **[NEW]**

### 8.1 API contract

```
POST /v1/verify
  { account_id, cheque_image | signature_crop, request_id }
→ { request_id,
    decision: PASS | REVIEW | FLAG | INSUFFICIENT_QUALITY,
    probability: float | null,          // null when INSUFFICIENT_QUALITY
    raw_score: float | null,
    matched_signatory_id: str | null,
    quality: { detector_conf, ink_coverage, stamp_fraction, qc_status },
    model_version, preproc_version, threshold_version,
    latency_ms }

POST /v1/enroll     { account_id, signatory_id, card_image }
GET  /v1/health     — model loaded, DB reachable, version triple
GET  /v1/metrics    — Prometheus: latency, decision mix, refusal rate, score histogram
```

`decision` is authoritative. `probability` is advisory and must be rendered on the teller UI as a
band with an explicit uncertainty note — never as a bare percentage.

### 8.2 Non-negotiables

- **Determinism.** Same input → same output. Pin model, preprocessing, and threshold versions in
  every response and every audit row. No randomness at inference.
- **Audit trail.** Every request logged with the version triple, all per-reference scores, the
  decision, and the teller's eventual override. This is both a regulatory requirement and the
  source of the retraining labels in §8.4.
- **Privacy.** Crops carry no names or account numbers in filenames (Stage A already does this —
  keep it). Encrypt embeddings and crops at rest; access-control the reference store. Note that
  **an embedding is biometric data** under most data-protection regimes — it is not anonymised
  just because it is a float vector.
- **Latency budget.** Detection ≈ 200 ms, preprocessing ≈ 30 ms, embedding ≈ 20 ms (CPU),
  DB + scoring ≈ 10 ms → **< 500 ms p95**. Batch enrolment runs offline.
- **Failure mode.** Any internal error, timeout, or version mismatch → `INSUFFICIENT_QUALITY` →
  teller. **The service must never fail open to PASS.**

### 8.3 Shadow deployment (mandatory before any auto-decision)

Run the service alongside the existing manual process for **≥3 months**. Log predictions; do not
act on them. Compare against teller decisions. Only after the shadow-mode confusion matrix is
stable and understood does auto-pass get enabled — and then only above `t_high`.

### 8.4 Continuous improvement loop

Teller decisions on the review band are exactly the labels the dataset lacks — including, over
time, **real attempted forgeries**. Harvest them, re-derive thresholds quarterly, retrain
semi-annually, and re-embed the entire reference database on every model version bump (§4).
Monitor score-distribution drift; a sudden shift usually means a scanner or paper-stock change,
not a model problem.

---

## 9. Execution Order & Effort

| # | Task | Blocks | Effort |
|---|---|---|---|
| 1 | Restore source cards; re-crop to **PNG** with path-keyed mapping | everything | 0.5 d |
| 2 | Rebuild + validate `manifest.csv`; reconcile the 82 missing / 1 orphan crops | training | 0.5 d |
| 3 | Manually sub-label the 15 joint-account cards | training correctness | 0.5 d |
| 4 | Implement §3.3 preprocessing as **one shared module**; visually verify ~100 outputs | everything downstream | 2 d |
| 5 | QC gate (§3.2) + writer-disjoint splits (§3.5) | evaluation validity | 1 d |
| 6 | Acquire CEDAR / BHSig260; verify licensing | forgery concept | 0.5 d |
| 7 | Pretrain on public data (step 2 of the ladder) | — | 1 d |
| 8 | Fine-tune on bank data (ArcFace + triplet) | — | 2 d |
| 9 | Label-cleaning loop (§3.4) → retrain | metric quality | 1 d |
| 10 | s-norm cohort + isotonic calibration + threshold derivation | scoring honesty | 1 d |
| 11 | Full evaluation report with CIs and slices (§7) | go/no-go | 1 d |
| 12 | **Collect in-house skilled forgeries** | truthful FAR | 2 d (parallel, start early) |
| 13 | Microservice + audit logging + shadow mode | launch | 3 d |

**Do not reorder 1–5 after 7–8.** Retraining on a fixed manifest is cheap; discovering after
launch that the test set leaked or that positives contained two different people is not.

---

## Appendix A — Changes from v1, with rationale

| # | v1 | v2 | Why |
|---|---|---|---|
| 1 | Card = identity | Card = identity **except** the 15 multi-crop joint accounts | Verified: `713020002674701` holds two distinct signatories. Naive labelling asserts two people are one. |
| 2 | Silent on data integrity | 82 missing crops, 1 orphan, jpg/png mix, filename-keyed mapping collision risk | Measured; each is a silent-failure source in the loader |
| 3 | Crops as JPEG | **PNG** | DCT ringing on thin strokes is card-specific noise the metric will learn as identity |
| 4 | "Public models fail — train from ImageNet" | Public models fail *zero-shot*; use them as pretraining, and as the **only** source of skilled forgeries | We have 0 forgeries; refusing public data means never learning the concept |
| 5 | Adaptive threshold / binarise | Flat-field + CLAHE, keep grayscale; binary mask only for deskew | Binarisation on tinted low-quality scans speckles and discards pen pressure |
| 6 | Deskew unconditionally | Deskew with ±20° clamp, skip on low ink or compact blobs | Blind minAreaRect on sparse crops rotates arbitrarily |
| 7 | Resize to 224×224 | Aspect-preserving fit onto **256×128** | Measured AR spans 0.44–5.50; squashing makes aspect distortion outrank handwriting |
| 8 | (absent) | Colour-space stamp removal **before** grayscale | Observed stamps overprinting signatures; impossible to remove after grayscale |
| 9 | Plain triplet loss | **ArcFace + batch-hard triplet**, P×K with K=2 | One positive per anchor makes hard-positive mining vacuous; ArcFace supplies a dense stable gradient |
| 10 | Rotation ±15° | **±8°**, plus elastic warp, stamp occlusion, background swap | Post-deskew residual tilt is small; elastic warp is what substitutes for absent intra-writer samples |
| 11 | Split unspecified | Writer-disjoint train/val/**calibration**/test | Image-level splits inflate EER 2–3×; thresholds fitted on val or test invalidate the report |
| 12 | Thresholds 0.80 / 0.50 | Derived from a calibration split against an agreed FAR budget, versioned in config | The v1 values were invented and are not even in post-calibration units |
| 13 | Cosine similarity reported directly | s-norm + isotonic calibration → `P(genuine)`; ECE ≤ 0.05 | Raw cosine is not a probability and varies in meaning per customer |
| 14 | (absent) | **Quality gate returning `INSUFFICIENT_QUALITY`** | The only real defence against confident scores on blank boxes and stamps |
| 15 | max/mean over all references | `max`, or `mean(top-2)` when ≥3 | One bad reference manufactures false rejects |
| 16 | EER only | EER + FAR@FRR + FRR@FAR + bootstrap CIs, split random vs skilled, plus slice metrics | Random-forgery EER understates skilled-forgery risk by roughly 4× |
| 17 | (absent) | Embedding version pinning + full DB re-embed on model change | Embeddings across model versions are not comparable; this bites at the first upgrade |
| 18 | Implied day-one auto-decisioning | Triage at launch; auto-decisioning only after ≥3 months of shadow mode | The dataset cannot support auto-pass thresholds yet |
| 19 | (absent) | In-house skilled-forgery collection (~2 h/person → ~500 samples) | Highest-ROI action available; nothing else closes this gap |
