"""Layer 3: BioGPT personalized narrative summary.

Loads BioGPT once at startup (if available) and generates a short,
constrained paragraph.

If generation fails, callers can return null and still provide Layer 1.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


PROMPT_TEMPLATE = (
    "You are a clinical decision-support assistant that writes concise summaries. "
    "Use only the provided patient facts. Do not invent diagnoses, medications, or test orders. "
    "Write 3-5 sentences summarizing the patient's cardiovascular risk profile and likely relevant risk factors.\n\n"
    "Patient facts:\n"
    "- Age: {age} years\n"
    "- Gender: {gender}\n"
    "- Systolic BP: {systolic_bp} mmHg\n"
    "- Diastolic BP: {diastolic_bp} mmHg\n"
    "- Cholesterol: {cholesterol} (mg/dL category)\n"
    "- Glucose: {glucose} (mg/dL category)\n"
    "- Smoking: {smoking}\n"
    "- Predicted fused risk level: {risk_level}\n\n"
    "Summary:" 
)


def _post_check_for_new_claims(text: str, layer1_tests: list[str]) -> None:
    """Light post-check: warn if BioGPT mentions tests not present in Layer 1."""
    try:
        if not text:
            return
        # Very lightweight keyword match.
        # We only log; we never block the response.
        mentioned_keywords = []
        for kw in ["OCT", "angiography", "fluorescein", "HbA1c", "lipid", "CT", "stress test", "referral"]:
            if kw.lower() in text.lower():
                mentioned_keywords.append(kw)
        if mentioned_keywords and layer1_tests:
            layer1_blob = " ".join(layer1_tests).lower()
            for kw in mentioned_keywords:
                if kw.lower() not in layer1_blob:
                    logger.warning("BioGPT may have mentioned an extra test '%s' not present in Layer 1 output.", kw)
    except Exception:
        pass


def generate_deterministic_summary(patient: Dict[str, Any], risk_level: str) -> str:
    """Generate a clean, clinical-grade narrative summary of the patient's risk profile."""
    age          = patient.get("age", 55)
    gender_val   = patient.get("gender")
    gender_str   = "female" if gender_val == 1 else "male" if gender_val == 2 else "patient"
    systolic_bp  = patient.get("systolic_bp", 120)
    diastolic_bp = patient.get("diastolic_bp", 80)
    cholesterol  = patient.get("cholesterol", 1)
    glucose      = patient.get("glucose", 1)
    smoking      = patient.get("smoking", 0)
    active       = patient.get("active", 1)

    # Human-readable labels
    chol_label = {1: "normal", 2: "above-normal", 3: "well above normal"}.get(cholesterol, "unknown")
    gluc_label = {1: "normal", 2: "above-normal", 3: "well above normal"}.get(glucose, "unknown")

    if systolic_bp >= 160 or diastolic_bp >= 100:
        bp_desc = f"stage-2 hypertension ({systolic_bp}/{diastolic_bp} mmHg)"
    elif systolic_bp >= 140 or diastolic_bp >= 90:
        bp_desc = f"stage-1 hypertension ({systolic_bp}/{diastolic_bp} mmHg)"
    elif systolic_bp >= 130 or diastolic_bp >= 85:
        bp_desc = f"prehypertensive blood pressure ({systolic_bp}/{diastolic_bp} mmHg)"
    else:
        bp_desc = f"normal blood pressure ({systolic_bp}/{diastolic_bp} mmHg)"

    # Contributing risk factors
    factors = []
    if systolic_bp >= 140 or diastolic_bp >= 90:
        factors.append("hypertension")
    if cholesterol > 1:
        factors.append(f"{chol_label} cholesterol")
    if glucose > 1:
        factors.append(f"{gluc_label} glucose levels")
    if smoking == 1:
        factors.append("active smoking")
    if active == 0:
        factors.append("physical inactivity")

    risk_sentence = {
        "Low":    "The overall cardiovascular risk is classified as Low, suggesting the patient is currently on a stable trajectory.",
        "Medium": "The overall cardiovascular risk is classified as Moderate, indicating a need for preventive lifestyle changes and closer clinical monitoring.",
        "High":   "The overall cardiovascular risk is classified as High, highlighting an urgent need for clinical follow-up and aggressive risk-factor management.",
    }.get(risk_level, "The cardiovascular risk level warrants clinical correlation.")

    factor_clause = (
        f" Key contributing factors identified include {', '.join(factors)}."
        if factors else
        " No major biometric risk factors were flagged from the provided clinical inputs."
    )

    summary = (
        f"The patient is a {age}-year-old {gender_str} presenting with {bp_desc}. "
        f"{risk_sentence}"
        f"{factor_clause} "
        f"Continued monitoring, adherence to prescribed lifestyle modifications, "
        f"and regular consultation with a healthcare provider are strongly advised."
    )
    return summary


class BioGPSummarizer:
    def __init__(self, model_name: str = "microsoft/biogpt"):
        self.model_name = model_name
        self._pipeline = None
        self._available = False

    def load(self) -> None:
        """Load model/pipeline once at app startup."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
            )
            # Apply decoding options once to avoid conflicting per-call defaults.
            self._pipeline.generation_config.update(
                max_new_tokens=140, do_sample=False, num_beams=3, early_stopping=True
            )
            self._available = True
        except Exception as e:
            logger.warning("BioGPT unavailable (%s). Layer 3 will return fallback summary.", e)
            self._available = False

    def generate(self, patient: Dict[str, Any], risk_level: str, layer1_tests: list[str]) -> Optional[str]:
        if not self._available or self._pipeline is None:
            return generate_deterministic_summary(patient, risk_level)

        gender_val = patient.get("gender")
        if gender_val == 2:
            gender_str = "Male"
        elif gender_val == 1:
            gender_str = "Female"
        else:
            gender_str = str(gender_val)

        smoking_raw = patient.get("smoking", 0)
        smoking_str = "Current" if int(smoking_raw) == 1 else "Not currently smoking"

        prompt = PROMPT_TEMPLATE.format(
            age=patient.get("age"),
            gender=gender_str,
            systolic_bp=patient.get("systolic_bp"),
            diastolic_bp=patient.get("diastolic_bp"),
            cholesterol=patient.get("cholesterol"),
            glucose=patient.get("glucose"),
            smoking=smoking_str,
            risk_level=risk_level,
        )

        try:
            out = self._pipeline(prompt, return_full_text=False)
            text = out[0].get("generated_text") if out else None

            # ── Quality gates ──────────────────────────────────────────────
            if not text or len(text.strip()) < 30:
                return generate_deterministic_summary(patient, risk_level)

            text = " ".join(text.split())   # normalise whitespace

            # Detect looping / prompt-echo: BioGPT tends to re-generate its
            # own prompt fragments ("Risk level:", "Summary:", "Patient facts:")
            _loop_markers = [
                "Risk level:", "Summary:", "Patient facts:",
                "Systolic BP:", "Diastolic BP:", "Cholesterol:",
                "You are a clinical",
            ]
            if sum(text.count(m) for m in _loop_markers) >= 2:
                return generate_deterministic_summary(patient, risk_level)

            # Reject junk artifacts from the base model
            if any(kw in text for kw in ["10%", "20%", "<", ">", "http", "=="]):
                return generate_deterministic_summary(patient, risk_level)

            # Truncate at the first sentence boundary after ~300 chars so we
            # never return an unreasonably long block to the UI
            if len(text) > 350:
                cut = text.rfind(".", 0, 350)
                if cut > 50:
                    text = text[: cut + 1]

            _post_check_for_new_claims(text, layer1_tests)
            return text
        except Exception as e:
            logger.warning("BioGPT generation failed: %s. Using fallback summary.", e)
            return generate_deterministic_summary(patient, risk_level)

