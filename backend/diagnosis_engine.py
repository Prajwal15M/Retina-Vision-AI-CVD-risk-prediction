"""Layer 4: Clinical diagnosis narrative using HuggingFace zero-shot NLI.

Uses facebook/bart-large-mnli (zero-shot-classification) to score candidate
clinical findings against the patient profile, then assembles a structured
diagnosis paragraph.  Falls back to a rule-based paragraph if the model is
unavailable.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MODEL_NAME = "facebook/bart-large-mnli"

# Candidate clinical findings scored by the NLI model
_CANDIDATES = [
    "hypertensive retinopathy",
    "diabetic retinopathy",
    "atherosclerotic vascular disease",
    "cardiac arrhythmia risk",
    "metabolic syndrome",
    "smoking-related vascular damage",
    "sedentary lifestyle cardiovascular risk",
    "normal cardiovascular profile",
]


class DiagnosisEngine:
    def __init__(self):
        self._pipe = None
        self._available = False

    def load(self) -> None:
        try:
            from transformers import pipeline
            self._pipe = pipeline(
                "zero-shot-classification",
                model=_MODEL_NAME,
            )
            self._available = True
            logger.info("[OK] DiagnosisEngine loaded (%s)", _MODEL_NAME)
        except Exception as exc:
            logger.warning("DiagnosisEngine unavailable (%s). Using rule-based fallback.", exc)
            self._available = False

    def generate(
        self,
        patient: Dict[str, Any],
        risk_level: str,
        image_confidence: float,
        tabular_confidence: float,
        layer1: Dict[str, Any],
    ) -> str:
        """Return a structured diagnosis paragraph."""
        if not self._available or self._pipe is None:
            return self._rule_diagnosis(patient, risk_level, image_confidence, tabular_confidence, layer1)

        try:
            sys_bp  = float(patient.get("systolic_bp", 0) or 0)
            dia_bp  = float(patient.get("diastolic_bp", 0) or 0)
            chol    = int(patient.get("cholesterol", 1) or 1)
            gluc    = int(patient.get("glucose", 1) or 1)
            smoking = int(patient.get("smoking", 0) or 0)
            active  = int(patient.get("active", 1))

            hypothesis = (
                f"This patient has {risk_level.lower()} cardiovascular risk "
                f"with BP {sys_bp}/{dia_bp} mmHg, cholesterol category {chol}, "
                f"glucose category {gluc}, smoking={'yes' if smoking else 'no'}, "
                f"active={'yes' if active else 'no'}."
            )
            result = self._pipe(hypothesis, candidate_labels=_CANDIDATES, multi_label=True)
            top_labels = [label for label, score in zip(result["labels"], result["scores"]) if score > 0.3]
            if not top_labels:
                top_labels = result["labels"][:2]

            # Augment rule-based output with NLI top findings
            base_html = self._rule_diagnosis(patient, risk_level, image_confidence, tabular_confidence, layer1)
            nli_html = "<br>".join(f"&#9679; {lbl.title()}" for lbl in top_labels)
            return base_html.replace(
                "<h5 class=\"diagnosis-heading\">Affected Regions</h5>",
                f"<h5 class=\"diagnosis-heading\">AI-Identified Findings</h5>"
                f"<p class=\"diagnosis-text\">{nli_html}</p>"
                f"<h5 class=\"diagnosis-heading\">Affected Regions</h5>",
            )
        except Exception as exc:
            logger.warning("DiagnosisEngine NLI failed (%s). Using rule fallback.", exc)
            return self._rule_diagnosis(patient, risk_level, image_confidence, tabular_confidence, layer1)

    # ── Rule-based fallback ───────────────────────────────────────────
    def _rule_diagnosis(self, patient, risk_level, img_conf, tab_conf, layer1) -> str:
        sys_bp = float(patient.get("systolic_bp", 0) or 0)
        dia_bp = float(patient.get("diastolic_bp", 0) or 0)
        chol   = int(patient.get("cholesterol", 1) or 1)
        gluc   = int(patient.get("glucose", 1) or 1)
        
        # Build Affected Regions based on inputs
        regions = []
        if sys_bp >= 140 or dia_bp >= 90:
            regions.append("<b>Left Ventricle</b><br>Left ventricular hypertrophy due to sustained high blood pressure")
        if chol >= 2:
            regions.append("<b>Aorta</b><br>Increased aortic stiffness and potential aneurysm risk<br><br><b>Coronary Arteries</b><br>Accelerated atherosclerosis in coronary vessels")
        if gluc >= 2:
            regions.append("<b>Retinal Vessels</b><br>Microaneurysms and potential diabetic retinopathy")
        
        if not regions:
            regions.append("<b>General</b><br>No specific structural damage detected, but ongoing monitoring is advised")
        
        regions_html = "<br><br>".join(regions)
        
        # Build Recommended Tests
        tests = layer1.get("recommended_tests", [])
        if not tests:
            tests = [
                "ECG to assess left ventricular hypertrophy",
                "Echocardiogram for ventricular wall thickness",
                "24-hour ambulatory blood pressure monitoring",
                "Coronary calcium score CT scan"
            ]
        tests_html = "".join([f"&rarr; {test}<br>" for test in tests])
        
        # Build Lifestyle Advice
        advice = layer1.get("lifestyle_advice", [])
        if not advice:
            advice = [
                "Reduce sodium intake to <2g/day",
                "Regular aerobic exercise (150 min/week)",
                "DASH diet implementation",
                "Stress management techniques",
                "Limit alcohol consumption"
            ]
        advice_html = "".join([f"&#10003; {item}<br>" for item in advice])
        
        return f"""
        <div class="diagnosis-wrapper">
            <h5 class="diagnosis-heading">Affected Regions</h5>
            <p class="diagnosis-text">{regions_html}</p>
            
            <h5 class="diagnosis-heading">Recommended Tests</h5>
            <p class="diagnosis-text">{tests_html}</p>
            
            <h5 class="diagnosis-heading">Lifestyle Advice</h5>
            <p class="diagnosis-text">{advice_html}</p>
        </div>
        """

