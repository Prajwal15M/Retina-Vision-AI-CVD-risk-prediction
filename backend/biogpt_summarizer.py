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
    age = patient.get("age", 55)
    gender_val = patient.get("gender")
    gender_str = "female" if gender_val == 1 else "male" if gender_val == 2 else "patient"
    
    systolic_bp = patient.get("systolic_bp", 120)
    diastolic_bp = patient.get("diastolic_bp", 80)
    cholesterol = patient.get("cholesterol", 1)
    glucose = patient.get("glucose", 1)
    smoking = patient.get("smoking", 0)
    
    # Analyze contributing risk factors
    factors = []
    if systolic_bp >= 140 or diastolic_bp >= 90:
        factors.append("elevated blood pressure")
    if cholesterol > 1:
        factors.append("above-normal cholesterol")
    if glucose > 1:
        factors.append("elevated glucose")
    if smoking == 1:
        factors.append("active smoking status")
        
    risk_desc = {
        "LOW": "indicates a low overall risk, suggesting the patient is currently on a stable cardiovascular trajectory.",
        "MEDIUM": "indicates a moderate overall risk, suggesting a need for preventive changes and closer clinical tracking.",
        "HIGH": "indicates an elevated overall risk, highlighting a critical need for clinical follow-up and risk-factor control."
    }.get(risk_level.upper(), "indicates a need for standard clinical correlation.")
    
    factor_clause = ""
    if factors:
        factor_clause = f" Contributing risk factors include {', '.join(factors)}."
    else:
        factor_clause = " No major biometric risk factors were flagged in the patient's record."
        
    summary = (
        f"The patient is a {age}-year-old {gender_str} whose fused cardiovascular disease (CVD) risk is classified as {risk_level}. "
        f"Our integrated neural network and clinical feature analysis {risk_desc}"
        f"{factor_clause} Continued monitoring, adherence to lifestyle recommendations, and consultation with a healthcare provider are advised."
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
            self._available = True
        except Exception as e:
            logger.warning("BioGPT unavailable (%s). Layer 3 will return fallback summary.", e)
            self._available = False

    def generate(self, patient: Dict[str, Any], risk_level: str, layer1_tests: list[str]) -> Optional[str]:
        if not self._available or self._pipeline is None:
            return generate_deterministic_summary(patient, risk_level)

        gender_val = patient.get("gender")
        if gender_val == 1:
            gender_str = "Male"
        elif gender_val == 2:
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
            out = self._pipeline(
                prompt,
                max_new_tokens=140,
                do_sample=False,
                num_beams=3,
                early_stopping=True,
                return_full_text=False,
            )
            text = out[0].get("generated_text") if out else None
            
            # If text is empty or low quality (e.g. base model completion artifact of risk categories)
            if not text or len(text.strip()) < 30 or any(kw in text for kw in ["10%", "20%", "<", ">"]):
                return generate_deterministic_summary(patient, risk_level)

            # Ensure it's not too long and roughly paragraph-like.
            text = " ".join(text.split())
            # Post-check (warn only).
            _post_check_for_new_claims(text, layer1_tests)
            return text
        except Exception as e:
            logger.warning("BioGPT generation failed: %s. Using fallback summary.", e)
            return generate_deterministic_summary(patient, risk_level)

