"""
app.py — CVD Risk Prediction API
=================================
Two-stage pipeline:
  Stage 1: retina-image validation gate  (retina_validator.py)
  Stage 2: CVD risk prediction           (cvd_pipeline.py)

Additional inference-time explainability:
  POST /api/explain        — Layer 1 (rules) + Layer 2 (SHAP) + Layer 3 (BioGPT)
  POST /api/report/generate — PDF report combining all layers

Run:
    set PYTHONIOENCODING=utf-8
    py -3.11 -m uvicorn app:app --host 127.0.0.1 --port 8001
"""

from pathlib import Path
import io, traceback, tempfile, os, base64
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

from cvd_pipeline import predict_cvd, ValidationError, PipelineError, build_framingham_features
from gradcam_stub import make_gradcam_overlay_base64
from rules_engine import build_layer1_rules
from shap_explainer import shap_explain_patient
from biogpt_summarizer import BioGPSummarizer
from diagnosis_engine import DiagnosisEngine
from report_generator import generate_report

try:
    import tensorflow as tf
except Exception as exc:
    tf = None
    _TF_ERR = str(exc)
else:
    _TF_ERR = None

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).resolve().parent.parent
IMAGE_MODEL_PATH = BASE_DIR / "cvd_model_best.keras"
TABULAR_DIR      = BASE_DIR / "tabular_model_outputs"

# Configurable retina validation threshold.
# 0.50 = permissive | 0.60 = recommended default | 0.70 = strict
RETINA_THRESHOLD: float = 0.60

# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(title="CVD Risk Prediction API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models at startup ────────────────────────────────────────────
print("Loading models...")

image_model = None
if tf is not None:
    try:
        image_model = tf.keras.models.load_model(str(IMAGE_MODEL_PATH), compile=False)
        print("[OK] Image model loaded")
    except Exception as e:
        print(f"[WARN] Image model failed: {e}")
else:
    print(f"[WARN] TensorFlow unavailable: {_TF_ERR}")

tabular_model = None
scaler        = None
feature_cols  = None

_tab_model_path = TABULAR_DIR / "tabular_best_model.pkl"
_scaler_path    = TABULAR_DIR / "tabular_scaler.pkl"
_feat_path      = TABULAR_DIR / "tabular_feature_cols.pkl"

if _tab_model_path.exists() and _scaler_path.exists() and _feat_path.exists():
    try:
        tabular_model = joblib.load(str(_tab_model_path))
        scaler        = joblib.load(str(_scaler_path))
        feature_cols  = joblib.load(str(_feat_path))
        print("[OK] Tabular model loaded")
    except Exception as e:
        print(f"[WARN] Tabular model failed: {e}")
else:
    print("[WARN] Tabular model files not found in tabular_model_outputs/")

# BioGPT — loaded once at startup; Layer 3 returns null if unavailable
bio_gpt = BioGPSummarizer()
bio_gpt.load()

# Diagnosis engine — zero-shot NLI; falls back to rules if unavailable
diagnosis_engine = DiagnosisEngine()
diagnosis_engine.load()

MODEL_BACKEND = "tensorflow" if image_model is not None else "heuristic"
print(f"Backend: {MODEL_BACKEND}")


# ── Helpers ───────────────────────────────────────────────────────────
def _build_shap_row(payload: dict):
    """Build the 19-feature Framingham vector for SHAP from form payload."""
    age          = float(payload.get("age", 0))
    gender       = int(payload.get("gender", 1))
    height       = float(payload.get("height", 170))
    weight       = float(payload.get("weight", 70))
    systolic_bp  = float(payload.get("systolic_bp", 120))
    diastolic_bp = float(payload.get("diastolic_bp", 80))
    cholesterol  = int(payload.get("cholesterol", 1))
    glucose      = int(payload.get("glucose", 1))
    smoking      = int(payload.get("smoking", 0))
    alcohol      = int(payload.get("alcohol", 0))
    active       = int(payload.get("active", 1))
    return build_framingham_features(
        age, gender, height, weight,
        systolic_bp, diastolic_bp,
        cholesterol, glucose, smoking, alcohol, active,
    )

FRAMINGHAM_FEATURE_NAMES = [
    "male", "age", "education", "currentSmoker", "cigsPerDay",
    "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes",
    "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose",
    "pulse_pressure", "smoker_intensity", "chol_age_ratio", "hyp_diabetes",
]


# ── Endpoints ─────────────────────────────────────────────────────────
@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "model_backend": MODEL_BACKEND}


@app.post("/validate-retina")
async def validate_retina_endpoint(
    image:     UploadFile = File(...),
    threshold: float      = RETINA_THRESHOLD,
):
    """
    Stage 1 — Retina image confirmation gate.
    Call after file selection, before proceeding to patient form.
    Returns label, confidence, and per-heuristic scores for transparency.
    """
    from retina_validator import validate as _validate_retina
    allowed = {"image/jpeg", "image/png", "image/jpg"}
    if image.content_type not in allowed:
        return JSONResponse(status_code=422, content={
            "valid": False, "label": "non-retina", "confidence": 0.0,
            "message": "Invalid file type. Please upload a JPG or PNG image.",
        })
    img_bytes = await image.read()
    if len(img_bytes) > 10 * 1024 * 1024:
        return JSONResponse(status_code=422, content={
            "valid": False, "label": "non-retina", "confidence": 0.0,
            "message": "File too large. Maximum size is 10MB.",
        })
    result = _validate_retina(img_bytes, threshold=threshold)
    status = 200 if result.is_retina else 422
    return JSONResponse(status_code=status, content={
        "valid":      result.is_retina,
        "label":      result.label,
        "confidence": result.confidence,
        "threshold":  result.threshold,
        "message":    result.message,
        "scores":     result.scores,
    })


@app.post("/predict")
async def predict(
    image:        UploadFile = File(...),
    age:          float = Form(...),
    gender:       int   = Form(...),
    height:       float = Form(...),
    weight:       float = Form(...),
    systolic_bp:  float = Form(...),
    diastolic_bp: float = Form(...),
    cholesterol:  int   = Form(...),   # 1=normal, 2=above normal, 3=well above normal
    glucose:      int   = Form(...),   # 1=normal, 2=above normal, 3=well above normal
    smoking:      int   = Form(0),     # 0=no, 1=yes
    alcohol:      int   = Form(0),
    active:       int   = Form(1),
    threshold:    float = Form(RETINA_THRESHOLD),
):
    """
    Two-stage pipeline:
      Stage 1 — retina validation gate (blocks non-retina images)
      Stage 2 — CVD risk prediction (image model + tabular model)

    Returns prediction + Grad-CAM overlay (null until implemented).
    Call /api/explain separately for SHAP + BioGPT (they can be slow).
    """
    try:
        img_bytes = await image.read()
        payload   = dict(
            age=age, gender=gender, height=height, weight=weight,
            systolic_bp=systolic_bp, diastolic_bp=diastolic_bp,
            cholesterol=cholesterol, glucose=glucose,
            smoking=smoking, alcohol=alcohol, active=active,
        )

        result = predict_cvd(
            image_bytes=img_bytes,
            payload=payload,
            image_model=image_model,
            tabular_model=tabular_model,
            scaler=scaler,
            feature_cols=feature_cols,
            threshold=threshold,
        )

        # Grad-CAM overlay (null until a real implementation is wired in)
        img_idx = ["Low", "Medium", "High"].index(result["image_model"]["risk"])
        gradcam = make_gradcam_overlay_base64(
            image_bytes=img_bytes,
            image_model=image_model,
            target_class_idx=img_idx,
        )

        return JSONResponse({
            **result,
            "gradcam_overlay_base64": gradcam,
            "model_backend": MODEL_BACKEND,
        })

    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=ve.detail)
    except PipelineError as pe:
        raise HTTPException(status_code=500, detail=str(pe))
    except HTTPException:
        raise
    except Exception as exc:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/explain")
async def explain(request: Request):
    """
    Runs inference-time explainability layers after /predict.
    Designed to be called asynchronously from the frontend so it
    doesn't block the main prediction response.

    Body (JSON):
      {
        "inputs":     { age, gender, height, weight, systolic_bp,
                        diastolic_bp, cholesterol, glucose, smoking,
                        alcohol, active },
        "risk_level": "Low" | "Medium" | "High"
      }

    Returns:
      layer1_rules, layer2_shap, layer3_biogpt_summary
    """
    try:
        body       = await request.json()
        inputs     = body.get("inputs", {})
        risk_level = body.get("risk_level", "Low")

        # Layer 1 — deterministic, always succeeds
        layer1 = build_layer1_rules(inputs, risk_level)

        # Layer 2 — SHAP (may be slow; isolated so failure doesn't break response)
        layer2 = None
        try:
            if tabular_model is not None:
                X_row = _build_shap_row(inputs)
                layer2 = shap_explain_patient(
                    tabular_model=tabular_model,
                    scaler=scaler,
                    feature_cols=FRAMINGHAM_FEATURE_NAMES,
                    X_row=X_row,
                    model_backend=MODEL_BACKEND,
                    top_k=10,
                    risk_label=risk_level,
                    risk_prob=round(float(body.get("risk_prob", 0)) / 100, 4),
                )
        except Exception as e:
            layer2 = {"chart_base64": None, "feature_contributions": [], "error": str(e)}

        # Layer 3 — BioGPT (may be slow; isolated so failure doesn't break response)
        layer3 = None
        try:
            layer3 = bio_gpt.generate(
                patient=inputs,
                risk_level=risk_level,
                layer1_tests=layer1.get("recommended_tests", []),
            )
        except Exception as e:
            layer3 = None
            print(f"[WARN] BioGPT failed: {e}")

        return JSONResponse({
            "layer1_rules":          layer1,
            "layer2_shap":           layer2,
            "layer3_biogpt_summary": layer3,
        })

    except Exception as exc:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/diagnosis")
async def diagnosis_endpoint(request: Request):
    """
    Layer 4 — structured clinical diagnosis paragraph.

    Body (JSON):
      {
        "inputs":             { age, gender, systolic_bp, diastolic_bp,
                                cholesterol, glucose, smoking, active, ... },
        "risk_level":         "Low" | "Medium" | "High",
        "image_confidence":   87.4,
        "tabular_confidence": 82.1,
        "layer1":             { at_risk_regions, recommended_tests, ... }
      }
    """
    try:
        body             = await request.json()
        inputs           = body.get("inputs", {})
        risk_level       = body.get("risk_level", "Low")
        image_confidence = float(body.get("image_confidence", 0))
        tab_confidence   = float(body.get("tabular_confidence", 0))
        layer1           = body.get("layer1") or {}

        text = diagnosis_engine.generate(
            patient=inputs,
            risk_level=risk_level,
            image_confidence=image_confidence,
            tabular_confidence=tab_confidence,
            layer1=layer1,
        )
        return JSONResponse({"diagnosis": text})
    except Exception as exc:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/report/generate")
async def generate_report_endpoint(request: Request, background_tasks: BackgroundTasks):
    """
    Generates a PDF report combining all layers.
    Reuses already-computed data — does not re-run the models.

    Body (JSON):
      {
        "patient":     { name, id, risk_level },
        "layer1":      { at_risk_regions, recommended_tests,
                         lifestyle_advice, disclaimer },
        "layer3_summary": "...",
        "chart_base64":   "..."   (base64 PNG from layer2_shap)
      }

    Returns: PDF file download.
    """
    tmp_chart = None
    tmp_pdf   = None
    try:
        body           = await request.json()
        patient        = body.get("patient", {})
        layer1         = body.get("layer1", {})
        layer3_summary = body.get("layer3_summary") or "No diagnosis available."
        heatmap_b64    = body.get("heatmap_base64")
        retina_b64     = body.get("retina_base64")

        # Save heatmap and retina to temp PNGs if provided
        if heatmap_b64:
            tmp_chart = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp_chart.write(base64.b64decode(heatmap_b64))
            tmp_chart.close()
            
        tmp_retina = None
        if retina_b64:
            tmp_retina = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp_retina.write(base64.b64decode(retina_b64))
            tmp_retina.close()

        # Generate PDF to a temp file
        tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        tmp_pdf.close()

        generate_report(
            patient=patient,
            layer1=layer1,
            layer3_summary=layer3_summary,
            output_path=tmp_pdf.name,
            heatmap_path=tmp_chart.name if tmp_chart else None,
            retina_path=tmp_retina.name if tmp_retina else None,
        )

        patient_name = patient.get("name", "patient").replace(" ", "_")
        filename     = f"CVD_Report_{patient_name}.pdf"

        def cleanup_files():
            for f in [tmp_chart, tmp_retina, tmp_pdf]:
                if f and os.path.exists(f.name):
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass

        background_tasks.add_task(cleanup_files)

        return FileResponse(
            path=tmp_pdf.name,
            media_type="application/pdf",
            filename=filename,
            background=None,
        )

    except Exception as exc:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc)) from exc
