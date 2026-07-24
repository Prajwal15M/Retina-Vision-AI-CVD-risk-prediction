"""
fundus_validator.py
Add this to your backend folder and import it in main.py.

Detects whether an uploaded image is a retinal fundus photograph
using three OpenCV heuristics:
  1. Color profile  — fundus images are predominantly orange/red
  2. Circular mask  — the retinal disc has a dark border; active pixels form a circle
  3. Brightness     — fundus images have a non-trivial illuminated region

None of these is perfect, but together they reliably reject:
  - Selfies / portraits
  - Documents / screenshots
  - Random photos
  - Blank / solid-color images

They accept:
  - Standard fundus camera photographs (any camera brand)
  - Slightly off-center or lower-quality fundus images
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class ValidationResult:
    is_fundus: bool
    reason: str       # shown to user if rejected
    scores: dict      # diagnostic info (useful for tuning thresholds)


def validate_fundus(image_bytes: bytes) -> ValidationResult:
    """
    Run all three heuristics and return a ValidationResult.
    All three must pass for the image to be accepted.
    """
    # Decode image bytes → numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return ValidationResult(
            is_fundus=False,
            reason="Could not decode the image. Please upload a valid JPG or PNG file.",
            scores={}
        )

    h, w = img.shape[:2]

    # ── Check 1: Minimum resolution ─────────────────────────────────
    if h < 100 or w < 100:
        return ValidationResult(
            is_fundus=False,
            reason="Image resolution is too low. Please upload a higher quality fundus photograph.",
            scores={"height": h, "width": w}
        )

    # ── Check 2: Color profile ───────────────────────────────────────
    # Fundus images are dominated by orange/red hues in the active region.
    # Convert to HSV and measure what fraction of non-black pixels fall
    # in the orange-red hue range (H: 0-25 and 160-180 in OpenCV HSV).

    hsv          = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness   = hsv[:, :, 2]

    # Active pixels = not near-black (brightness > 30)
    active_mask  = brightness > 30
    active_count = int(active_mask.sum())

    if active_count < (h * w * 0.10):
        return ValidationResult(
            is_fundus=False,
            reason="The image appears to be mostly black or empty. "
                   "Please upload a clear retinal fundus photograph.",
            scores={"active_fraction": active_count / (h * w)}
        )

    hue          = hsv[:, :, 0]
    # Orange-red: H in [0, 25] or [155, 180]
    orange_mask  = ((hue <= 25) | (hue >= 155)) & active_mask
    orange_ratio = float(orange_mask.sum()) / active_count

    # ── Check 3: Circular active region ─────────────────────────────
    # Real fundus images have a roughly circular bright region surrounded
    # by a black border (from the camera aperture).
    # Heuristic: compare the active-pixel area to the area of the
    # largest inscribed circle. For a fundus photo this ratio is high;
    # for a rectangular photo (selfie, document) it is low because
    # the photo fills the whole frame with no black border.

    # Bounding circle of the active region
    y_coords, x_coords = np.where(active_mask)
    if len(x_coords) == 0:
        return ValidationResult(
            is_fundus=False,
            reason="No content detected in the image.",
            scores={}
        )

    cx = float(x_coords.mean())
    cy = float(y_coords.mean())

    # Radius = mean distance from centroid to active pixels
    dists  = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
    radius = float(dists.mean())

    circle_area    = np.pi * radius ** 2
    fill_ratio     = active_count / circle_area  # ~1.0 for circular; <0.7 for rectangle filling frame

    # For a full rectangular photo (no dark border), active_count ≈ h*w and
    # circle_area << h*w → fill_ratio > 1.0 (active pixels > circle area).
    # We want fill_ratio close to 1.0 but not >> 1.0 (rectangle check).
    # Acceptable range: 0.55 – 1.30
    circular_ok = 0.45 <= fill_ratio <= 1.35

    # ── Check 4: Not grayscale ───────────────────────────────────────
    # Fundus images have colour. If all three channels are nearly identical
    # it's likely a scanned document, X-ray, or grayscale photo.
    b, g, r  = cv2.split(img)
    rg_diff  = float(np.mean(np.abs(r.astype(float) - g.astype(float))))
    gb_diff  = float(np.mean(np.abs(g.astype(float) - b.astype(float))))
    is_color = (rg_diff > 8) or (gb_diff > 8)

    # ── Collect scores ───────────────────────────────────────────────
    scores = {
        "orange_ratio":  round(orange_ratio, 3),
        "fill_ratio":    round(fill_ratio, 3),
        "circular_ok":   circular_ok,
        "is_color":      is_color,
        "active_fraction": round(active_count / (h * w), 3),
    }

    # ── Decision ─────────────────────────────────────────────────────
    # Thresholds are intentionally lenient to avoid false rejections
    # of unusual-but-valid fundus images.
    if not is_color:
        return ValidationResult(
            is_fundus=False,
            reason="The image appears to be grayscale. "
                   "Retinal fundus photographs should be in colour. "
                   "Please check your image and try again.",
            scores=scores
        )

    if orange_ratio < 0.15:
        return ValidationResult(
            is_fundus=False,
            reason="This does not appear to be a retinal fundus image. "
                   "Fundus photographs have a characteristic orange-red colour. "
                   "Please upload a retinal fundus photograph taken with a fundus camera.",
            scores=scores
        )

    if not circular_ok:
        return ValidationResult(
            is_fundus=False,
            reason="This does not look like a fundus photograph. "
                   "Fundus images have a circular retinal disc on a dark background. "
                   "Please upload a retinal fundus photograph.",
            scores=scores
        )

    return ValidationResult(is_fundus=True, reason="OK", scores=scores)
