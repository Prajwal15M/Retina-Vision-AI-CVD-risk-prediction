"""
retina_validator.py
===================
Stage 1 of the two-stage CVD prediction pipeline.

Determines whether an uploaded image is a retinal fundus photograph
by computing a confidence score (0.0 – 1.0) from four independent
OpenCV heuristics. The score is compared against a configurable
threshold before Stage 2 (CVD prediction) is allowed to run.

Architecture
------------
  upload → retina_validator.validate(img_bytes, threshold)
              ├── PASS  (confidence >= threshold) → CVD model
              └── FAIL  (confidence <  threshold) → block + user message

Heuristics (each contributes equally to the final score)
---------------------------------------------------------
  1. Orange/red dominance  — fundus images are warm-toned
  2. Circular active region — retinal disc sits on a dark border
  3. Color channel spread   — fundus images are not grayscale
  4. Dark border fraction   — fundus cameras produce a black surround

Threshold guidance
------------------
  0.50 — permissive, accepts most fundus images including low-quality
  0.60 — recommended default, good balance
  0.70 — strict, rejects borderline images
  Adjust RETINA_THRESHOLD in app.py to change the gate.

Tests
-----
  Run:  py -3.11 -m pytest backend/test_retina_validator.py -v
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict


# ── Result dataclass ─────────────────────────────────────────────────

@dataclass
class RetinaValidationResult:
    """Returned by validate(). Consumed by the /validate-retina endpoint."""
    is_retina:   bool          # True if confidence >= threshold
    confidence:  float         # 0.0 – 1.0 composite score
    threshold:   float         # threshold used for this call
    label:       str           # "retina" | "non-retina" | "unreadable"
    message:     str           # human-readable explanation shown to user
    scores:      Dict[str, float] = field(default_factory=dict)  # per-heuristic breakdown


# ── Public entry point ───────────────────────────────────────────────

def validate(image_bytes: bytes, threshold: float = 0.60) -> RetinaValidationResult:
    """
    Validate whether image_bytes is a retinal fundus photograph.

    Parameters
    ----------
    image_bytes : bytes
        Raw bytes of the uploaded image (JPG or PNG).
    threshold : float
        Minimum confidence required to pass. Default 0.60.
        Raise to be stricter, lower to be more permissive.

    Returns
    -------
    RetinaValidationResult
        .is_retina   — True if the image passes the gate
        .confidence  — composite score 0.0–1.0
        .label       — "retina" | "non-retina" | "unreadable"
        .message     — user-facing explanation
        .scores      — per-heuristic breakdown for transparency
    """
    # ── Decode ───────────────────────────────────────────────────────
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return RetinaValidationResult(
            is_retina=False, confidence=0.0, threshold=threshold,
            label="unreadable",
            message="Could not decode the image. Please upload a valid JPG or PNG file.",
        )

    h, w = img.shape[:2]

    # ── Hard reject: too small to be a fundus photo ───────────────────
    if h < 100 or w < 100:
        return RetinaValidationResult(
            is_retina=False, confidence=0.0, threshold=threshold,
            label="non-retina",
            message="Image resolution is too low for retinal analysis. "
                    "Please upload a higher-quality fundus photograph.",
            scores={"height": h, "width": w},
        )

    # ── Compute active (non-black) region ────────────────────────────
    hsv          = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness   = hsv[:, :, 2]
    active_mask  = brightness > 30          # pixels brighter than near-black
    active_count = int(active_mask.sum())
    total_pixels = h * w

    if active_count < total_pixels * 0.05:
        return RetinaValidationResult(
            is_retina=False, confidence=0.0, threshold=threshold,
            label="non-retina",
            message="The image appears to be mostly black or empty. "
                    "Please upload a clear retinal fundus photograph.",
            scores={"active_fraction": round(active_count / total_pixels, 3)},
        )

    # ── Heuristic 1: Orange/red dominance ────────────────────────────
    # Fundus images are warm-toned (orange, red, pink).
    # HSV hue 0-25 = red/orange, 155-180 = red/pink.
    # Score = fraction of active pixels in this hue range.
    # Ideal fundus: ~0.6–1.0. Non-fundus: typically < 0.2.
    hue          = hsv[:, :, 0]
    orange_mask  = ((hue <= 25) | (hue >= 155)) & active_mask
    orange_ratio = float(orange_mask.sum()) / active_count
    # Map to 0–1 score: 0.05 → 0.0, 0.50 → 1.0 (clamped)
    h1_score = float(np.clip((orange_ratio - 0.05) / 0.45, 0.0, 1.0))

    # ── Heuristic 2: Circular active region ──────────────────────────
    # Fundus images have a circular bright disc on a dark border.
    # We use the 90th-percentile distance from centroid as the radius
    # (more robust than mean for large filled discs).
    # fill_ratio = active_pixels / circle_area ≈ 0.78 for a perfect circle.
    y_coords, x_coords = np.where(active_mask)
    cx     = float(x_coords.mean())
    cy     = float(y_coords.mean())
    dists  = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
    radius = float(np.percentile(dists, 90))
    circle_area = np.pi * radius ** 2
    fill_ratio  = active_count / circle_area if circle_area > 0 else 0.0

    # Ideal range: 0.40–0.95. Score peaks at 0.78, falls off outside range.
    ideal_fill = 0.78
    fill_dev   = abs(fill_ratio - ideal_fill)
    h2_score   = float(np.clip(1.0 - fill_dev / 0.50, 0.0, 1.0))

    # ── Heuristic 3: Color channel spread (not grayscale) ────────────
    # Fundus images have visible colour. Grayscale images (X-rays,
    # documents) have near-identical R, G, B channels.
    b, g, r = cv2.split(img)
    rg_diff  = float(np.mean(np.abs(r.astype(float) - g.astype(float))))
    gb_diff  = float(np.mean(np.abs(g.astype(float) - b.astype(float))))
    max_diff = max(rg_diff, gb_diff)
    # Map: diff < 4 → 0.0 (grayscale), diff > 20 → 1.0 (colour)
    h3_score = float(np.clip((max_diff - 4.0) / 16.0, 0.0, 1.0))

    # ── Heuristic 4: Dark border fraction ────────────────────────────
    # Fundus cameras produce a black circular border around the disc.
    # A regular photo fills the whole frame — very few dark pixels.
    # dark_fraction = fraction of pixels that are near-black.
    dark_fraction = 1.0 - (active_count / total_pixels)
    # Ideal: 0.10–0.50 dark border. Score peaks at 0.25.
    h4_score = float(np.clip(1.0 - abs(dark_fraction - 0.25) / 0.35, 0.0, 1.0))

    # ── Composite confidence score ────────────────────────────────────
    # Weighted average — colour dominance and circularity are most
    # discriminative, so they get higher weight.
    weights    = [0.35, 0.30, 0.20, 0.15]
    heuristics = [h1_score, h2_score, h3_score, h4_score]
    confidence = float(sum(w * s for w, s in zip(weights, heuristics)))

    scores = {
        "orange_ratio":    round(orange_ratio, 3),
        "fill_ratio":      round(fill_ratio, 3),
        "dark_fraction":   round(dark_fraction, 3),
        "rg_diff":         round(rg_diff, 2),
        "gb_diff":         round(gb_diff, 2),
        "h1_color":        round(h1_score, 3),
        "h2_circular":     round(h2_score, 3),
        "h3_not_gray":     round(h3_score, 3),
        "h4_dark_border":  round(h4_score, 3),
        "active_fraction": round(active_count / total_pixels, 3),
    }

    print(f"[retina_validator] confidence={confidence:.3f} threshold={threshold} scores={scores}")

    # ── Gate decision ─────────────────────────────────────────────────
    if confidence >= threshold:
        return RetinaValidationResult(
            is_retina=True,
            confidence=round(confidence, 3),
            threshold=threshold,
            label="retina",
            message=f"Image confirmed as retinal fundus photograph "
                    f"(confidence {confidence * 100:.1f}%).",
            scores=scores,
        )

    # Build a specific message based on which heuristics failed most
    weak = sorted(
        [("colour dominance", h1_score),
         ("circular shape",   h2_score),
         ("colour channels",  h3_score),
         ("dark border",      h4_score)],
        key=lambda x: x[1]
    )
    weakest = weak[0][0]

    return RetinaValidationResult(
        is_retina=False,
        confidence=round(confidence, 3),
        threshold=threshold,
        label="non-retina",
        message=(
            f"This does not appear to be a retinal fundus photograph "
            f"(confidence {confidence * 100:.1f}%, required {threshold * 100:.0f}%). "
            f"Weakest signal: {weakest}. "
            "Please upload a retinal fundus image taken with a fundus camera."
        ),
        scores=scores,
    )
