"""
cvd_pipeline.py
===============
Modular two-stage pipeline for the CVD risk prediction app.

Stage 1: retina-image confirmation
Stage 2: CVD risk prediction

This module keeps the validation logic and the model inference logic separate
from the FastAPI endpoint so the workflow is easier to maintain, test, and extend.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from retina_validator import validate as validate_retina

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_MODEL_PATH = BASE_DIR / "cvd_model_improved.keras"
TABULAR_DIR = BASE_DIR / "tabular_model_outputs"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Low", "Medium", "High"]


class PipelineError(Exception):
    """Raised when the two-stage pipeline cannot complete safely."""


class ValidationError(PipelineError):
    """Raised when the uploaded image fails the retina validation gate."""

    def __init__(self, detail: Dict[str, Any]):
        self.detail = detail
        super().__init__("retina validation failed")


def build_framingham_features(
    age,
    gender,
    height,
    weight,
    systolic_bp,
    diastolic_bp,
    cholesterol,
    glucose,
    smoking,
    alcohol,
    active,
) -> np.ndarray:
    """Build the 19-feature vector expected by the tabular risk model."""
    male = 1 if gender == 2 else 0
    bmi = weight / ((height / 100) ** 2)
    current_smoker = int(smoking)
    pulse_pressure = systolic_bp - diastolic_bp
    chol_mgdl = {1: 180.0, 2: 220.0, 3: 270.0}.get(cholesterol, 180.0)
    gluc_val = {1: 85.0, 2: 112.0, 3: 150.0}.get(glucose, 85.0)
    prevalent_hyp = 1 if systolic_bp >= 140 or diastolic_bp >= 90 else 0
    chol_age_ratio = chol_mgdl / age if age > 0 else 0.0

    row = [
        male,
        age,
        1.0,
        current_smoker,
        10 if current_smoker else 0,
        0,
        0,
        prevalent_hyp,
        0,
        chol_mgdl,
        systolic_bp,
        diastolic_bp,
        bmi,
        72,
        gluc_val,
        pulse_pressure,
        current_smoker,
        chol_age_ratio,
        prevalent_hyp + 0,
    ]
    return np.array([row], dtype=float)


def _heuristic_image(img_array: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    gray = np.mean(img_array, axis=-1)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    edge_density = float(np.mean(np.abs(np.diff(gray, axis=0))))
    score = 0.45 + (contrast / 255.0) * 0.25 + (edge_density / 255.0) * 0.20
    if brightness < 90:
        score += 0.10
    score = min(0.99, max(0.05, score))
    idx = 2 if score >= 0.75 else (1 if score >= 0.45 else 0)
    probs = [{70.0, 25.0, 5.0}, {20.0, 55.0, 25.0}, {10.0, 25.0, 65.0}][idx]
    return {
        "risk": CLASS_NAMES[idx],
        "confidence": round(score * 100, 2),
        "probabilities": dict(
            zip(
                CLASS_NAMES,
                [10.0, 25.0, 65.0] if idx == 2 else ([20.0, 55.0, 25.0] if idx == 1 else [70.0, 25.0, 5.0]),
            )
        ),
    }


def _heuristic_tabular(age, systolic_bp, cholesterol, glucose, smoking) -> Dict[str, Any]:
    score = 0.45
    if age > 55:
        score += 0.12
    if systolic_bp > 140:
        score += 0.15
    if cholesterol >= 2:
        score += 0.10
    if glucose >= 2:
        score += 0.08
    if smoking == 1:
        score += 0.10
    score = min(0.99, max(0.05, score))
    return {"risk": "High" if score >= 0.7 else "Low", "confidence": round(score * 100, 2)}


def validate_uploaded_image(image_bytes: bytes, threshold: float) -> Dict[str, Any]:
    """Run Stage 1 retina validation and return a user-friendly result payload."""
    result = validate_retina(image_bytes, threshold=threshold)
    return {
        "valid": result.is_retina,
        "label": result.label,
        "confidence": result.confidence,
        "threshold": result.threshold,
        "message": result.message,
        "scores": result.scores,
    }


def predict_cvd(
    image_bytes: bytes,
    payload: Dict[str, Any],
    image_model: Any = None,
    tabular_model: Any = None,
    scaler: Any = None,
    feature_cols: Optional[list] = None,
    threshold: float = 0.60,
) -> Dict[str, Any]:
    """Run the full two-stage pipeline: validate retina first, then predict CVD risk."""
    validation = validate_uploaded_image(image_bytes, threshold=threshold)
    if not validation["valid"]:
        raise ValidationError(
            {
                "stage": "retina_validation",
                "label": validation["label"],
                "confidence": validation["confidence"],
                "threshold": validation["threshold"],
                "message": validation["message"],
            }
        )

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        img = Image.new("RGB", IMG_SIZE, color=(255, 255, 255))

    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    if image_model is not None:
        try:
            probs = image_model.predict(img_batch, verbose=0)[0]
            img_idx = int(np.argmax(probs))
            img_conf = float(probs[img_idx])
            image_result = {
                "risk": CLASS_NAMES[img_idx],
                "confidence": round(img_conf * 100, 2),
                "probabilities": {CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(3)},
            }
        except Exception as exc:
            raise PipelineError(f"Image model inference failed: {exc}") from exc
    else:
        image_result = _heuristic_image(img_array, {})
        img_conf = image_result["confidence"] / 100.0

    if tabular_model is not None and feature_cols is not None:
        try:
            X_p = build_framingham_features(
                payload["age"],
                payload["gender"],
                payload["height"],
                payload["weight"],
                payload["systolic_bp"],
                payload["diastolic_bp"],
                payload["cholesterol"],
                payload["glucose"],
                payload["smoking"],
                payload["alcohol"],
                payload["active"],
            )
            X_sc = scaler.transform(X_p)
            prob = float(tabular_model.predict_proba(X_sc)[:, 1][0])
            tab_result = {"risk": "High" if prob >= 0.5 else "Low", "confidence": round(prob * 100, 2)}
            tab_conf = prob
        except Exception as exc:
            raise PipelineError(f"Tabular model inference failed: {exc}") from exc
    else:
        tab_result = _heuristic_tabular(
            payload["age"],
            payload["systolic_bp"],
            payload["cholesterol"],
            payload["glucose"],
            payload["smoking"],
        )
        tab_conf = tab_result["confidence"] / 100.0

    combined_score = (img_conf * 0.6) + (tab_conf * 0.4)
    final_risk = "High" if combined_score >= 0.72 else ("Medium" if combined_score >= 0.55 else "Low")

    return {
        "image_model": image_result,
        "tabular_model": tab_result,
        "combined": {"risk": final_risk, "confidence": round(combined_score * 100, 2)},
        "validation": validation,
    }
