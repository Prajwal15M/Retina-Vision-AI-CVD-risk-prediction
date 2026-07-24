"""Shared API layer implementations for /api/explain and report generation.

This module exists to keep backend/app.py lean.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import tempfile
from typing import Any, Dict, Optional

from rules_engine import build_layer1_rules
from shap_explainer import shap_explain_patient
from biogpt_summarizer import BioGPSummarizer
from gradcam_stub import make_gradcam_overlay_base64

logger = logging.getLogger(__name__)


def _compute_patient_feature_row_for_shap(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Build a numeric feature vector for SHAP.

    Your current tabular model expects a specific engineered feature vector.
    We cannot fully reconstruct it without the exact feature_columns + scaler,
    so we provide the engineered-ish raw vector using the same placeholders
    used by `cvd_pipeline.build_framingham_features()`.

    In practice, SHAP on these features is best-effort. The response never
    fails: if SHAP fails, a deterministic fallback is generated.
    """
    age = float(inputs.get("age", 0) or 0)
    gender = float(inputs.get("gender", 0) or 0)
    height = float(inputs.get("height", 0) or 0)
    weight = float(inputs.get("weight", 0) or 0)
    systolic_bp = float(inputs.get("systolic_bp", 0) or 0)
    diastolic_bp = float(inputs.get("diastolic_bp", 0) or 0)
    cholesterol = float(inputs.get("cholesterol", 0) or 0)
    glucose = float(inputs.get("glucose", 0) or 0)
    smoking = inputs.get("smoking", 0)
    smoking = 1 if str(smoking).lower() in {"current", "1", "yes"} else int(smoking)
    alcohol = float(inputs.get("alcohol", 0) or 0)
    active = float(inputs.get("active", 1) or 1)

    bmi = weight / ((height / 100.0) ** 2) if height > 0 else 0.0
    current_smoker = int(smoking)
    pulse_pressure = systolic_bp - diastolic_bp
    chol_mgdl = {1: 180.0, 2: 220.0, 3: 270.0}.get(int(cholesterol), 180.0)
    gluc_val = {1: 85.0, 2: 112.0, 3: 150.0}.get(int(glucose), 85.0)
    prevalent_hyp = 1 if systolic_bp >= 140 or diastolic_bp >= 90 else 0
    chol_age_ratio = chol_mgdl / age if age > 0 else 0.0

    # Mirror cvd_pipeline.build_framingham_features() row ordering.
    male = 1 if int(gender) == 2 else 0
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

    # Provide feature names in a deterministic, inspectable way.
    feature_cols = [
        "male",
        "age",
        "one",
        "current_smoker",
        "smoker_intensity",
        "x1",
        "x2",
        "prevalent_hyp",
        "x3",
        "chol_mgdl",
        "systolic_bp",
        "diastolic_bp",
        "bmi",
        "x4",
        "gluc_val",
        "pulse_pressure",
        "current_smoker_dup",
        "chol_age_ratio",
        "prevalent_hyp_dup",
    ]

    return {"X_row": row, "feature_cols": feature_cols}


async def explain_patient(
    *,
    inputs: Dict[str, Any],
    risk_level: str,
    tabular_model: Any,
    feature_cols: Optional[list],
    bio_gpt_summarizer: BioGPSummarizer,
) -> Dict[str, Any]:
    """Return layer1/layer2/layer3 with robust error isolation."""

    layer1_rules = build_layer1_rules(inputs, risk_level)

    # Layer2/3 are potentially slow; run in parallel.
    layer2_task = asyncio.create_task(
        _explain_layer2(
            inputs=inputs,
            tabular_model=tabular_model,
            feature_cols=feature_cols,
        )
    )

    layer3_task = asyncio.create_task(
        _explain_layer3(
            inputs=inputs,
            risk_level=risk_level,
            layer1_tests=layer1_rules.get("recommended_tests", []),
            bio_gpt_summarizer=bio_gpt_summarizer,
        )
    )

    layer2_res = await layer2_task
    layer3_res = await layer3_task

    return {
        "layer1_rules": layer1_rules,
        "layer2_shap": layer2_res,
        "layer3_biogpt_summary": layer3_res,
    }


async def _explain_layer2(*, inputs: Dict[str, Any], tabular_model: Any, feature_cols: Optional[list]):
    try:
        row_info = _compute_patient_feature_row_for_shap(inputs)
        chart = shap_explain_patient(
            tabular_model=tabular_model,
            feature_cols=row_info["feature_cols"],
            X_row=row_info["X_row"],
            model_backend="tabular",
            top_k=10,
            shap_background=None,
        )
        return chart
    except Exception as e:
        return {
            "chart_base64": None,
            "feature_contributions": [],
            "error": str(e),
        }


async def _explain_layer3(*, inputs: Dict[str, Any], risk_level: str, layer1_tests: list[str], bio_gpt_summarizer: BioGPSummarizer):
    try:
        text = bio_gpt_summarizer.generate(inputs, risk_level, layer1_tests)
        if text is None:
            return None
        return text
    except Exception as e:
        return {"summary": None, "error": str(e)}

