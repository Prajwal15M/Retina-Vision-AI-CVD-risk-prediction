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
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image

from retina_validator import validate as validate_retina

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Low", "Medium", "High"]


class PipelineError(Exception):
    """Raised when the two-stage pipeline cannot complete safely."""


class ValidationError(PipelineError):
    """Raised when the uploaded image fails the retina validation gate."""

    def __init__(self, detail: Dict[str, Any]):
        self.detail = detail
        super().__init__("retina validation failed")


def build_cvd_features(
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
) -> pd.DataFrame:
    """Build the 27 features in model_config.json order."""
    age_days   = age * 365.25          # original dataset uses days
    bmi        = weight / ((height / 100) ** 2)
    pp         = systolic_bp - diastolic_bp
    map_val    = diastolic_bp + pp / 3.0
    bp_ratio   = systolic_bp / diastolic_bp
    hyp        = 1 if systolic_bp >= 140 or diastolic_bp >= 90 else 0
    pre_hyp    = 1 if (130 <= systolic_bp < 140 or 85 <= diastolic_bp < 90) else 0
    stage2_htn = 1 if systolic_bp >= 160 or diastolic_bp >= 100 else 0
    age_dec    = int(age // 10)
    bmi_cat    = (0 if bmi < 18.5 else 1 if bmi < 25 else 2 if bmi < 30 else 3)
    lifestyle  = int(smoking) + int(alcohol) + (1 - int(active))
    age_bmi    = age * bmi
    age_bp     = age * systolic_bp
    chol_gluc  = cholesterol * glucose
    bp_bmi     = systolic_bp * bmi
    # Inferred indicators. The saved LightGBM feature range is 0-4.
    met_risk   = int(cholesterol > 1) + int(glucose > 1) + hyp + int(bmi >= 30)

    # Column names must match model_config.json feature_columns exactly
    _COLS = [
        "age", "gender", "height", "weight",
        "ap_hi", "ap_lo",
        "cholesterol", "gluc", "smoke", "alco", "active",
        "age_years", "age_decade", "bmi", "bmi_category",
        "pulse_pressure", "map", "bp_ratio",
        "hypertension", "prehypertension", "stage2_htn", "lifestyle_risk",
        "age_bmi", "age_bp", "chol_gluc", "bp_bmi", "metabolic_risk",
    ]
    row = [
        age_days, gender, height, weight,
        systolic_bp, diastolic_bp,
        cholesterol, glucose, smoking, alcohol, active,
        age, age_dec, bmi, bmi_cat,
        pp, map_val, bp_ratio,
        hyp, pre_hyp, stage2_htn, lifestyle,
        age_bmi, age_bp, chol_gluc, bp_bmi, met_risk,
    ]
    return pd.DataFrame([row], columns=_COLS)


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
    """Build the 19-feature Framingham vector (kept for SHAP / legacy callers)."""
    male = 1 if gender == 2 else 0
    bmi = weight / ((height / 100) ** 2)
    current_smoker = int(smoking)
    pulse_pressure = systolic_bp - diastolic_bp
    chol_mgdl = {1: 180.0, 2: 220.0, 3: 270.0}.get(cholesterol, 180.0)
    gluc_val = {1: 85.0, 2: 112.0, 3: 150.0}.get(glucose, 85.0)
    prevalent_hyp = 1 if systolic_bp >= 140 or diastolic_bp >= 90 else 0
    chol_age_ratio = chol_mgdl / age if age > 0 else 0.0

    row = [
        male, age, 1.0, current_smoker,
        10 if current_smoker else 0, 0, 0, prevalent_hyp, 0,
        chol_mgdl, systolic_bp, diastolic_bp, bmi, 72, gluc_val,
        pulse_pressure, current_smoker, chol_age_ratio, prevalent_hyp + 0,
    ]
    return np.array([row], dtype=float)


class CVDEnsemble:
    """Use the same four-model probability function for inference and SHAP."""

    def __init__(self, cfg, scaler, xgb, lgb, mlp, rf):
        self.columns = cfg["feature_columns"]
        self.threshold = float(cfg["optimal_threshold"])
        self.weights = np.array([cfg["ensemble_weights"][k] for k in ("xgb", "lgb", "mlp", "rf")])
        self.scaler = scaler
        self.xgb, self.lgb, self.mlp, self.rf = xgb, lgb, mlp, rf
        if not np.isfinite(self.weights).all() or min(self.weights) <= 0:
            raise PipelineError("Invalid ensemble weights")
        for names in (scaler.feature_names_in_, xgb.feature_names_in_, lgb.feature_name(), rf.feature_names_in_):
            if list(names) != self.columns:
                raise PipelineError("Model features do not match model_config.json")

    def predict_proba(self, rows):
        # Tree split thresholds use raw units. Only the MLP expects robust scaling.
        X = pd.DataFrame(rows, columns=self.columns)
        probabilities = np.array([
            self.xgb.predict_proba(X)[:, 1],
            self.lgb.predict(X),
            self.mlp.predict_proba(self.scaler.transform(X))[:, 1],
            self.rf.predict_proba(X)[:, 1],
        ])
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
            raise PipelineError("Invalid tabular probabilities")
        p = np.average(probabilities, axis=0, weights=self.weights)
        return np.column_stack((1 - p, p))


def image_risk_score(probs):
    """Expected ordinal severity on a 0-1 scale, independent of winning class."""
    if (np.shape(probs) != (3,) or not np.isclose(sum(probs), 1)
            or any(p < 0 or p > 1 for p in probs)):
        raise PipelineError("Invalid image probabilities")
    return float(probs[2]) + 0.5 * float(probs[1])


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
    threshold: float = 0.57,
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
    except Exception as exc:
        raise ValidationError({"stage": "retina_validation", "label": "unreadable",
                               "message": "Could not decode image."}) from exc

    if image_model is None or tabular_model is None:
        raise PipelineError("Prediction requires the image model and complete tabular ensemble")
    img_batch = np.asarray(img.resize(IMG_SIZE), dtype=np.float32)[None] / 255.0
    probs = image_model.predict(img_batch, verbose=0)[0]
    img_score = image_risk_score(probs)
    img_idx = int(np.argmax(probs))
    image_result = {
        "risk": CLASS_NAMES[img_idx],
        "confidence": round(float(probs[img_idx]) * 100, 2),
        "probabilities": {name: round(float(p) * 100, 2) for name, p in zip(CLASS_NAMES, probs)},
    }

    X = build_cvd_features(**payload)
    tab_conf = float(tabular_model.predict_proba(X)[0, 1])
    tab_result = {
        "risk": "High" if tab_conf >= tabular_model.threshold else "Low",
        "confidence": round(tab_conf * 100, 2),
    }
    combined_score = img_score * 0.6 + tab_conf * 0.4
    final_risk = "High" if combined_score >= 0.72 else ("Medium" if combined_score >= 0.55 else "Low")

    return {
        "image_model": image_result,
        "tabular_model": tab_result,
        "combined": {"risk": final_risk, "confidence": round(combined_score * 100, 2)},
        "validation": validation,
    }
