"""Layer 1: Rule-based clinical guidance (deterministic).

This module contains transparent, traceable if/elif logic.
No ML is used here.

The rules are intentionally simple and explainable. They map
structured clinical fields + the fused predicted risk level
into:
  - at_risk_regions
  - recommended_tests
  - lifestyle_advice
plus a shared disclaimer.
"""

from __future__ import annotations

from typing import Any, Dict, List


DISCLAIMER = (
    "This is a decision-support tool based on submitted inputs and model outputs. "
    "It is not a substitute for professional clinical judgment, diagnosis, or treatment."
)


def _append_unique(items: List[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def build_layer1_rules(inputs: Dict[str, Any], risk_level: str) -> Dict[str, Any]:
    """Return structured, deterministic guidance.

    inputs expects keys that are already used by the backend fusion pipeline:
      age, gender, height, weight,
      systolic_bp, diastolic_bp,
      cholesterol, glucose,
      smoking, alcohol, active
    """

    # Normalize
    systolic_bp = float(inputs.get("systolic_bp", 0) or 0)
    diastolic_bp = float(inputs.get("diastolic_bp", 0) or 0)
    cholesterol = float(inputs.get("cholesterol", 0) or 0)
    glucose = float(inputs.get("glucose", 0) or 0)

    # Some frontends may provide smoking as string; backend currently expects int.
    smoking_raw = inputs.get("smoking", 0)
    smoking = smoking_raw
    if isinstance(smoking_raw, str):
        smoking = 1 if smoking_raw.lower() in {"current", "yes", "1"} else 0
    smoking = int(smoking)

    active_raw = inputs.get("active", 1)
    active = int(active_raw) if active_raw is not None else 1

    alcohol_raw = inputs.get("alcohol", 0)
    alcohol = int(alcohol_raw) if alcohol_raw is not None else 0

    at_risk_regions: List[str] = []
    recommended_tests: List[str] = []
    lifestyle_advice: List[str] = []

    # ---- Blood pressure → cardiovascular / hypertensive risk
    if systolic_bp >= 160 or diastolic_bp >= 100:
        _append_unique(at_risk_regions, "Hypertensive cardiovascular risk")
        _append_unique(lifestyle_advice, "Discuss blood-pressure optimization with a clinician")
        _append_unique(recommended_tests, "Urgent clinical follow-up")
    elif systolic_bp >= 140 or diastolic_bp >= 90:
        _append_unique(at_risk_regions, "Cardiovascular/hypertensive risk")
        _append_unique(recommended_tests, "Ophthalmic evaluation for hypertensive changes")
        _append_unique(lifestyle_advice, "Reduce sodium/salt intake")

    # ---- Cholesterol → diabetic/atherosclerotic-related ocular risk
    if cholesterol >= 240:
        _append_unique(at_risk_regions, "Atherosclerotic/vascular risk")
        _append_unique(recommended_tests, "Lipid panel (repeat/confirm) and cardiovascular risk workup")
        _append_unique(lifestyle_advice, "Dietary modification: reduce saturated fats and trans fats")
    elif cholesterol >= 200:
        _append_unique(at_risk_regions, "Elevated cholesterol–related risk")
        _append_unique(recommended_tests, "Lipid panel and cardiovascular risk stratification")
        _append_unique(lifestyle_advice, "Limit refined sugars and maintain heart-healthy diet")

    # ---- Glucose → diabetic retinopathy risk
    if glucose >= 126:
        _append_unique(at_risk_regions, "Diabetic/Hyperglycemic retinopathy risk")
        _append_unique(recommended_tests, "Fasting glucose and HbA1c")
        _append_unique(lifestyle_advice, "Monitor glucose; discuss diabetic management")
    elif glucose >= 100:
        _append_unique(at_risk_regions, "Prediabetes–related risk")
        _append_unique(recommended_tests, "Screening for prediabetes/diabetes (HbA1c)")
        _append_unique(lifestyle_advice, "Increase physical activity and reduce refined carbohydrates")

    # ---- Smoking → vascular + ocular risk
    if smoking == 1:
        _append_unique(at_risk_regions, "Smoking-associated vascular injury risk")
        _append_unique(recommended_tests, "Cardiovascular risk assessment (as appropriate)")
        _append_unique(lifestyle_advice, "Smoking cessation support (programs/medication as appropriate)")

    # ---- Activity level
    if active == 0:
        _append_unique(lifestyle_advice, "Engage in regular moderate-intensity exercise (as cleared by clinician)")

    # ---- Alcohol
    if alcohol == 1:
        _append_unique(lifestyle_advice, "Limit alcohol intake; discuss safe limits with clinician")

    # ---- Risk-level based test escalation
    risk_level_norm = (risk_level or "").upper()

    if risk_level_norm == "LOW":
        _append_unique(recommended_tests, "Routine annual screening")
        _append_unique(lifestyle_advice, "Maintain healthy lifestyle and attend routine follow-ups")
    elif risk_level_norm == "MEDIUM":
        _append_unique(recommended_tests, "Consider OCT and metabolic labs")
        _append_unique(lifestyle_advice, "Follow-up sooner with cardiology/primary care")
    else:  # HIGH / default
        _append_unique(recommended_tests, "Urgent ophthalmology/clinical referral")
        _append_unique(recommended_tests, "Consider advanced imaging (e.g., OCT ± angiography) per clinician")
        _append_unique(lifestyle_advice, "Review medications and risk-factor control plans with a clinician")

    # ---- Defensive defaults
    if not at_risk_regions:
        _append_unique(at_risk_regions, "General cardiovascular/retinal risk")
    if not recommended_tests:
        _append_unique(recommended_tests, "Clinical evaluation as appropriate")
    if not lifestyle_advice:
        _append_unique(lifestyle_advice, "Maintain heart-healthy habits")

    return {
        "at_risk_regions": at_risk_regions,
        "recommended_tests": recommended_tests,
        "lifestyle_advice": lifestyle_advice,
        "disclaimer": DISCLAIMER,
    }

