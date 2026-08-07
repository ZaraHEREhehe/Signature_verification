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


def signature_mask(bgr, keep_frac=0.10):
    """
    The signature alone: ink, minus red annotation, minus ruled lines, minus small
    leftovers such as the printed "(Block Letters)" and "Will Sign" labels.

    Small leftovers are dropped by connected component size relative to the largest
    component. A signature is one or a few big strokes; form labels are many small ones.
    This is what makes ink coverage and border margin mean anything - measured on the raw
    mask, ruled lines and pen circles reach the crop edge and every crop looks clipped.
    """
    ink = ink_mask(bgr) & ~red_mask(bgr) & ~line_mask(ink_mask(bgr))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return ink
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = areas.max()
    keep = {i + 1 for i, a in enumerate(areas) if a >= keep_frac * biggest}
    return np.isin(lab, list(keep))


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
