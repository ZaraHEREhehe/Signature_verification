"""
Shared image primitives for signature crops.

This module is deliberately the ONLY place that decides what counts as "ink", what counts
as "paper" and what counts as "red annotation". Stage B3 (quality gate) and Stage B4
(preprocessing) both import from here, and later the live microservice will too. If
enrolment and verification ever disagree about these definitions, accuracy quietly dies,
so there is exactly one definition of each.

Colour note, measured on the real cards rather than assumed:
  * Red pen circles and red stamps ARE separable by hue.
  * The purple "FORECAST" stamp and the blue "askaribank" stamp are NOT. Measured on
    real crops, both land in the same hue band as ordinary blue pen ink (100-130 in
    OpenCV's 0-179 scale). No colour rule can remove them without also removing blue
    signatures, so we do not pretend otherwise: `red_fraction` covers red/magenta only.
"""

from pathlib import Path

import cv2
import numpy as np

# ---- tunables, measured not guessed ----
INK_RATIO = 0.85       # a pixel is ink if it is this much darker than local paper
BG_KERNEL_FRAC = 0.12  # background estimator kernel, as a fraction of the crop's short side
BG_KERNEL_MIN = 9
RED_SAT_MIN = 60       # below this a pixel has no reliable hue
RED_VAL_MIN = 30       # near-black pixels have unstable hue
RED_HUE_LO = 12        # OpenCV hue: red wraps around 0
RED_HUE_HI = 145       # ... and magenta/violet sits above this


def load_bgr(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read {path}")
    return img


def _bg_kernel(shape):
    k = int(min(shape[:2]) * BG_KERNEL_FRAC)
    k = max(BG_KERNEL_MIN, k)
    return k + 1 if k % 2 == 0 else k


def estimate_background(gray):
    """
    Paper colour at every pixel. Morphological closing with a kernel wider than a pen
    stroke swallows the strokes and leaves the paper, which handles the tinted cards
    (yellow, green, cream) that a global threshold gets wrong.
    """
    k = _bg_kernel(gray.shape)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def flat_field(gray):
    """Grayscale divided by its own paper colour -> near-white paper, strokes preserved."""
    bg = estimate_background(gray).astype(np.float32)
    norm = gray.astype(np.float32) / np.maximum(bg, 1.0)
    return np.clip(norm, 0.0, 1.0)


def ink_mask(bgr):
    """Boolean mask of pen strokes: darker than the local paper."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return flat_field(gray) < INK_RATIO


def red_mask(bgr):
    """
    Red / magenta annotation ink - the circles staff draw around signatures, and red
    stamps. Deliberately NOT called stamp_mask: blue and violet stamps are not
    separable from blue pen ink by colour (see module docstring).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    chromatic = (S >= RED_SAT_MIN) & (V >= RED_VAL_MIN)
    reddish = (H < RED_HUE_LO) | (H >= RED_HUE_HI)
    return chromatic & reddish


def line_mask(mask):
    """
    Long straight runs: the form's ruled lines and box borders. A signature stroke is
    never a third of the crop wide AND one pixel tall, so this separates cleanly.
    """
    m = mask.astype(np.uint8)
    h, w = mask.shape
    out = np.zeros_like(m)
    for ksize, axis in ((max(15, w // 3), 0), (max(15, h // 3), 1)):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, 1) if axis == 0 else (1, ksize))
        out |= cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    # thicken slightly so the line's anti-aliased edge goes with it
    return cv2.dilate(out, np.ones((3, 3), np.uint8), iterations=1).astype(bool)


def keep_large_components(mask, keep_frac=0.10):
    """
    Drop connected components far smaller than the largest one. A signature is one or a
    few big strokes; printed leftovers like "(Block Letters)" or "Will Sign" that survive
    the ink/red/line filters are many small ones, so size relative to the biggest component
    separates them cleanly.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = areas.max()
    keep = {i + 1 for i, a in enumerate(areas) if a >= keep_frac * biggest}
    return np.isin(lab, list(keep))


def signature_mask(bgr, keep_frac=0.10):
    """
    The signature alone: ink, minus red annotation, minus ruled lines, minus small
    leftovers such as the printed "(Block Letters)" and "Will Sign" labels.

    This is what makes ink coverage and border margin mean anything - measured on the raw
    mask, ruled lines and pen circles reach the crop edge and every crop looks clipped.
    """
    ink = ink_mask(bgr) & ~red_mask(bgr) & ~line_mask(ink_mask(bgr))
    return keep_large_components(ink, keep_frac)


def ink_bbox(mask):
    """(x1, y1, x2, y2) of the ink, or None when there is no ink."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def border_margin(mask, shape, pct=2.0):
    """
    Smallest gap between the signature and any edge, as a fraction of the crop.
    Near zero means the signature runs off the edge - the box clipped it.

    Uses the 2nd/98th percentile of ink coordinates rather than the absolute min/max.
    A single surviving speck of printed label in a corner would otherwise drag the
    bounding box to the edge and make every crop look clipped.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = shape[:2]
    x1, x2 = np.percentile(xs, [pct, 100 - pct])
    y1, y2 = np.percentile(ys, [pct, 100 - pct])
    return round(float(min(x1 / w, y1 / h, (w - x2) / w, (h - y2) / h)), 4)


def measure(bgr):
    """All Stage B3 metrics for one crop."""
    h, w = bgr.shape[:2]
    raw = ink_mask(bgr)
    red = red_mask(bgr)
    sig = signature_mask(bgr)
    total = float(h * w)
    n_raw = int(raw.sum())

    return {
        "width": w,
        "height": h,
        "aspect": round(w / h, 3) if h else 0.0,
        # coverage of the signature alone - the number the quality gate reasons about
        "ink_coverage": round(int(sig.sum()) / total, 4),
        # everything dark, including rules, labels and annotation. A big gap between
        # this and ink_coverage means a cluttered crop.
        "raw_coverage": round(n_raw / total, 4),
        # red annotation as a share of all ink: "how much of this is pen circling"
        "red_fraction": round(int((red & raw).sum()) / n_raw, 4) if n_raw else 0.0,
        "border_margin": border_margin(sig, bgr.shape),
    }


# =====================================================================================
# Stage B4 - preprocessing pipeline
#
# Turns a raw colour crop into the single-channel image both training and live
# verification will see. Enrolment and verification MUST call preprocess() - never the
# individual steps in some other order, and never skip a step "just this once". That is
# exactly how the two paths drift apart and accuracy quietly dies (see module docstring).
#
# Order matters and matches the plan doc:
#   1. remove red pen marks           (needs colour, so it runs first)
#   2. remove ruled lines/borders     (skipped if that would erase too much real ink)
#   3. flatten paper colour, then boost contrast   (never binarised)
#   4. deskew                         (skipped on sparse or blob-shaped ink)
#   5. trim to the ink, plus a margin
#   6. resize onto a fixed canvas, padded white
# =====================================================================================

# ---- tunables, not guessed: see Signature_verfication_plan2.md section 8 ----
CANVAS_W = 256
CANVAS_H = 128
TRIM_MARGIN_FRAC = 0.06        # margin added around the ink bbox, as a fraction of its own size
MAX_ROTATION_DEG = 20.0        # never straighten by more than this
MIN_INK_FOR_DESKEW = 40        # px; below this an orientation estimate isn't trustworthy
MIN_ELONGATION_FOR_DESKEW = 1.3  # major/minor eigenvalue ratio; below this the ink is a
                                  # blob with no dominant direction, not a line to level
DESKEW_SEARCH_STEP = 1.0         # degree resolution of the projection-profile angle search
DESKEW_HIST_BINS = 40            # FIXED bin count - must not scale with rotated span, or
                                  # shrinking span alone inflates the score (see _deskew_angle)
DESKEW_MIN_IMPROVEMENT = 1.15    # candidate angle must beat angle=0 by this ratio to be used
LINE_REMOVAL_MAX_INK_LOSS = 0.15  # skip line removal if it would erase more than this
                                   # share of the ink - a long flourish looks like a ruled line
CLAHE_CLIP = 2.0
CLAHE_GRID = 8

PREPROC_VERSION = "b4-v1"


def _ink_ratio_mask(gray, bg):
    """Same definition as ink_mask/flat_field (darker than local paper), but reusing an
    already-computed background so repeated steps don't each re-estimate it."""
    ratio = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    return ratio < INK_RATIO


def _inpaint(gray, mask, bg):
    """Replace masked pixels with the local paper colour - erases without leaving a hard edge."""
    out = gray.copy()
    out[mask] = bg[mask]
    return out


def remove_red(gray, bgr, bg):
    """Step 1. Detected in colour (needs the original bgr); applied to the grayscale
    working image so nothing downstream ever treats red annotation as ink."""
    return _inpaint(gray, red_mask(bgr), bg)


def remove_lines(gray, bg):
    """Step 2. Returns (gray, skipped). Guarded: some signatures have a long horizontal
    flourish that a line detector cannot tell apart from a ruled line, so if "removing
    lines" would erase a large share of the ink, it's more likely a flourish - leave it."""
    ink = _ink_ratio_mask(gray, bg)
    n_ink = int(ink.sum())
    if n_ink == 0:
        return gray, True
    lines = line_mask(ink) & ink
    if lines.sum() / n_ink > LINE_REMOVAL_MAX_INK_LOSS:
        return gray, True
    return _inpaint(gray, lines, bg), False


def even_paper(gray, bg):
    """Step 3a. Flattens paper colour to a uniform level and returns the ink mask used by
    steps 4-5, computed with the same "darker than local paper" rule QC uses - measured
    once here rather than re-derived per step."""
    flat = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0), 0.0, 1.0)
    mask = keep_large_components(flat < INK_RATIO)
    return (flat * 255).astype(np.uint8), mask


def boost_contrast(gray_u8):
    """Step 3b. CLAHE contrast boost - cosmetic only, never used to redefine what counts
    as ink. Deliberately not a hard black/white threshold: these scans are poor and on
    tinted paper, and binarising produces speckle and throws away pen pressure, which
    genuinely helps tell writers apart."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_GRID, CLAHE_GRID))
    return clahe.apply(gray_u8)


def _elongated_enough(mask):
    """Cheap pre-filter: is there a dominant direction at all? A signature that's roughly
    as wide as it is tall (a compact blob, or a loop-heavy flourish) has no reliable
    baseline to level, and guessing one is worse than leaving it alone."""
    ys, xs = np.nonzero(mask)
    if len(xs) < MIN_INK_FOR_DESKEW:
        return False
    pts = np.column_stack([xs, ys]).astype(np.float64)
    cov = np.cov((pts - pts.mean(axis=0)).T)
    eigvals = np.linalg.eigvalsh(cov)
    return eigvals[0] > 1e-6 and eigvals[1] / eigvals[0] >= MIN_ELONGATION_FOR_DESKEW


def _deskew_angle(gray_shape, mask):
    """
    Signed degrees that would level the ink. Two simpler approaches were tried first and
    both measurably failed on this data before landing on this one:

    1. PCA on the raw ink pixels. Its raw angle exceeded 45 degrees for 22 of 200 sampled
       OK crops - not real handwriting slant, but the axis locking onto a loop or flourish
       instead of the writing baseline, especially on crops close to square. Clipping those
       to +-20 degrees didn't fix it, it just hid a wrong answer inside the allowed range.

    2. Projection-profile search (try every candidate angle, keep the one that packs ink
       into the tightest horizontal bands) fixed most of that, but its histogram used a bin
       COUNT proportional to the rotated span. That makes the score mechanically larger for
       any rotation that merely shrinks the vertical extent - a pure geometry artifact, not
       evidence of a better baseline - and it pulled a clearly-level "VOID" crop and others
       to the -20 degree wall every time, never +20, which is the signature of a mechanical
       bias rather than genuine per-crop signal.

    This version fixes that: a FIXED bin count (so shrinking span no longer inflates the
    score on its own), a minimum-improvement margin over doing nothing (so a flat, ambiguous
    curve doesn't get an arbitrary winner), and a check that a result sitting at the +-20
    wall is an actual local peak and not a trend still climbing past the limit we're willing
    to correct - in which case we leave the crop alone rather than force a capped guess.

    Returns 0.0 (no rotation) when there isn't enough ink to trust an estimate, the ink is
    too blob-like to have a dominant direction (see _elongated_enough), or no candidate
    angle clearly beats leaving the crop as it is.
    """
    if not _elongated_enough(mask):
        return 0.0
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)
    h, w = gray_shape[:2]
    center = (w / 2.0, h / 2.0)

    def score(angle):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated_y = cv2.transform(pts, m).reshape(-1, 2)[:, 1]
        hist, _ = np.histogram(rotated_y, bins=DESKEW_HIST_BINS)
        # sum of squared bin counts: sharply concentrated rows score higher than ink
        # smeared evenly across many rows, i.e. this rewards a level baseline - fixed bin
        # count so the score can't be inflated just by the span shrinking (see docstring)
        return float(np.square(hist.astype(np.float64)).sum())

    angles = np.arange(-MAX_ROTATION_DEG, MAX_ROTATION_DEG + 1e-9, DESKEW_SEARCH_STEP)
    scores = [score(a) for a in angles]
    best_i = int(np.argmax(scores))
    best_angle, best_score = float(angles[best_i]), scores[best_i]

    if best_score < score(0.0) * DESKEW_MIN_IMPROVEMENT:
        return 0.0  # no candidate angle clearly beats doing nothing

    if abs(best_angle) >= MAX_ROTATION_DEG - 1e-6:
        beyond = score(best_angle + np.sign(best_angle) * DESKEW_SEARCH_STEP * 3)
        if beyond > best_score:
            return 0.0  # still improving past our correction limit - not a real optimum

    return best_angle


def deskew(gray, mask):
    """Step 4. Rotates so the signature sits level. Rotation padding is filled white
    (paper), never black."""
    angle = _deskew_angle(gray.shape, mask)
    if angle == 0.0:
        return gray, mask, 0.0
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated_gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    rotated_mask = cv2.warpAffine(mask.astype(np.uint8), m, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated_gray, rotated_mask.astype(bool), angle


def trim_to_ink(gray, mask, margin_frac=TRIM_MARGIN_FRAC):
    """Step 5. Crops to the ink's bounding box plus a margin. Removes the varying padding
    left over from the detector's box, which would otherwise leak "which card this came
    from" into the model instead of the handwriting."""
    bbox = ink_bbox(mask)
    if bbox is None:
        return gray
    x1, y1, x2, y2 = bbox
    h, w = gray.shape[:2]
    mx = int(round((x2 - x1) * margin_frac))
    my = int(round((y2 - y1) * margin_frac))
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    return gray[y1:y2, x1:x2]


def fit_to_canvas(gray, canvas_w=CANVAS_W, canvas_h=CANVAS_H, pad_value=255):
    """Step 6. Resizes onto a fixed canvas, keeping the aspect ratio, padded white.
    Forcing a square canvas would stretch a wide signature far more than a compact one,
    and that stretch would become a stronger signal than the handwriting - crops in this
    data range 0.44-5.5 in width/height."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.full((canvas_h, canvas_w), pad_value, dtype=np.uint8)
    scale = min(canvas_w / w, canvas_h / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)
    canvas = np.full((canvas_h, canvas_w), pad_value, dtype=np.uint8)
    x0, y0 = (canvas_w - new_w) // 2, (canvas_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def preprocess(bgr):
    """
    Stage B4. The one cleaning path both enrolment and live verification must call.

    Returns (canvas, meta): canvas is a uint8 array shaped (CANVAS_H, CANVAS_W); meta
    records what actually happened (for logging/debugging, never for changing behaviour
    downstream - a model must not see different code paths depending on its own output).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = estimate_background(gray)

    gray = remove_red(gray, bgr, bg)
    gray, line_removal_skipped = remove_lines(gray, bg)
    gray, mask = even_paper(gray, bg)
    gray, mask, deskew_deg = deskew(gray, mask)
    trimmed_gray = trim_to_ink(gray, mask)
    boosted = boost_contrast(trimmed_gray)
    canvas = fit_to_canvas(boosted)

    meta = {
        "preproc_version": PREPROC_VERSION,
        "line_removal_skipped": line_removal_skipped,
        "deskew_deg": round(deskew_deg, 2),
        "ink_px": int(mask.sum()),
    }
    return canvas, meta


if __name__ == "__main__":
    # Quick manual sanity check - not the B4 batch driver (that's a separate script that
    # will walk the manifest the way compute_qc.py does). This just lets you eyeball one
    # crop's cleaned output before wiring it into anything.
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("usage: python sigproc.py <crop.png> [out.png]")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_clean.png")
    canvas, info = preprocess(load_bgr(src))
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise SystemExit("encode failed")
    buf.tofile(str(dst))
    print(f"{src.name} -> {dst.name}  {info}")
