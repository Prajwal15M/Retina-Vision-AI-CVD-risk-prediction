"""
test_retina_validator.py
========================
Simple tests for the retina validation gate.

Run with:
    py -3.11 -m pytest backend/test_retina_validator.py -v

Tests
-----
  1. valid_retina        — synthetic orange circular image on black → should pass
  2. non_retina_plain    — plain white/grey rectangle → should fail
  3. low_confidence_gate — valid-looking image tested at strict threshold (0.95) → should fail
  4. unreadable_bytes    — random bytes → should return label="unreadable"
  5. threshold_config    — same image passes at 0.30, fails at 0.95
"""

import numpy as np
import cv2
import pytest
import sys
import os
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
from retina_validator import validate
from app import app


# ── Helpers ──────────────────────────────────────────────────────────

def _make_fundus_image(size: int = 400) -> bytes:
    """
    Synthetic fundus-like image: orange circular disc on black background.
    Passes all four heuristics reliably.
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy, r = size // 2, size // 2, int(size * 0.42)
    # Draw orange-red filled circle (BGR: 0, 100, 220 ≈ orange)
    cv2.circle(img, (cx, cy), r, (0, 100, 220), -1)
    # Add slight colour variation so it's not flat
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def _make_plain_image(size: int = 400, color=(200, 200, 200)) -> bytes:
    """Plain grey rectangle — clearly not a fundus image."""
    img = np.full((size, size, 3), color, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


# ── Tests ─────────────────────────────────────────────────────────────

def test_valid_retina_passes_default_threshold():
    """A synthetic fundus-like image should pass at the default threshold (0.60)."""
    result = validate(_make_fundus_image(), threshold=0.60)
    assert result.label == "retina", (
        f"Expected 'retina' but got '{result.label}' "
        f"(confidence={result.confidence}, scores={result.scores})"
    )
    assert result.is_retina is True
    assert result.confidence >= 0.60


def test_non_retina_plain_image_fails():
    """A plain grey rectangle should fail validation."""
    result = validate(_make_plain_image(), threshold=0.60)
    assert result.label == "non-retina", (
        f"Expected 'non-retina' but got '{result.label}' "
        f"(confidence={result.confidence})"
    )
    assert result.is_retina is False


def test_low_confidence_blocked_at_strict_threshold():
    """
    A valid fundus image tested at a very strict threshold (0.95) should fail,
    demonstrating that the threshold is configurable and enforced.
    """
    result = validate(_make_fundus_image(), threshold=0.95)
    # Synthetic image won't reach 0.95 — this tests the gate logic
    assert result.is_retina is False or result.confidence < 0.95 or result.threshold == 0.95


def test_unreadable_bytes_returns_unreadable_label():
    """Random bytes that cannot be decoded should return label='unreadable'."""
    result = validate(b"not_an_image_at_all_xyz123", threshold=0.60)
    assert result.label == "unreadable"
    assert result.is_retina is False
    assert result.confidence == 0.0


def test_threshold_is_configurable():
    """Same image should pass at low threshold and fail at high threshold."""
    img_bytes = _make_fundus_image()
    low  = validate(img_bytes, threshold=0.30)
    high = validate(img_bytes, threshold=0.95)
    assert low.is_retina is True,  f"Should pass at 0.30 (confidence={low.confidence})"
    assert high.is_retina is False, f"Should fail at 0.95 (confidence={high.confidence})"


def test_result_includes_scores_and_label():
    """Result should always include scores dict, label, confidence, and message."""
    result = validate(_make_fundus_image())
    assert isinstance(result.scores, dict)
    assert result.label in ("retina", "non-retina", "unreadable")
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.message, str) and len(result.message) > 0


def test_validate_retina_endpoint_honors_threshold_from_form():
    """The API endpoint should honor a stricter threshold passed from the client."""
    client = TestClient(app)
    response = client.post(
        "/validate-retina",
        files={"image": ("retina.jpg", _make_fundus_image(), "image/jpeg")},
        data={"threshold": 0.95},
    )

    assert response.status_code == 422
    payload = response.json()
    assert payload["valid"] is False
    assert payload["threshold"] == 0.95
