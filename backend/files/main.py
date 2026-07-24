"""
CVD Risk Prediction API
Serves both models:
  - Fundus image model (EfficientNetB0 → Low/Medium/High)
  - Tabular ensemble (XGBoost + LightGBM + RF + MLP → CVD probability)

Run with:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd
import tensorflow as tf
import xgboost as xgb
import lightgbm as lgb
import joblib
import json
import os
import io
from PIL import Image

# ── Config ──────────────────────────────────────────────────────────
IMAGE_MODEL_PATH  = "models/cvd_model_improved.keras"
TABULAR_MODEL_DIR = "models/cvd_models"
IMG_SIZE          = (224, 224)
CLASS_NAMES       = ["Low", "Medium", "High"]

app = FastAPI(title="CVD Risk Prediction API", version="1.0.0")

# Allow React frontend (localhost:3000 or any origin during dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models once at startup ──────────────────────────────────────
print("Loading models...")

# 1. Fundus image model
image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH)
print("✅ Image model loaded")

# 2. Tabular ensemble
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(os.path.join(TABULAR_MODEL_DIR, "xgb_cvd_model.json"))

lgb_model = lgb.Booster(model_file=os.path.join(TABULAR_MODEL_DIR, "lgb_cvd_model.txt"))

rf_model  = joblib.load(os.path.join(TABULAR_MODEL_DIR, "rf_cvd_model.pkl"))
mlp_model = joblib.load(os.path.join(TABULAR_MODEL_DIR, "mlp_cvd_model.pkl"))
scaler    = joblib.load(os.path.join(TABULAR_MODEL_DIR, "robust_scaler.pkl"))

with open(os.path.join(TABULAR_MODEL_DIR, "model_config.json")) as f:
    config = json.load(f)

FEATURE_COLS       = config["feature_columns"]
OPTIMAL_THRESHOLD  = config["optimal_threshold"]
ENSEMBLE_WEIGHTS   = config["ensemble_weights"]

print("✅ Tabular ensemble loaded")


# ── Feature engineering (mirrors your training notebook) ─────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_years"]      = df["age"] / 365.25
    df["age_decade"]     = (df["age_years"] // 10).astype(int)
    df["bmi"]            = df["weight"] / ((df["height"] / 100) ** 2)
    df["bmi_category"]   = pd.cut(df["bmi"],
                                   bins=[0, 18.5, 25, 30, 100],
                                   labels=[0, 1, 2, 3]).astype(int)
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
    df["map"]            = (df["ap_hi"] + 2 * df["ap_lo"]) / 3
    df["bp_ratio"]       = df["ap_hi"] / df["ap_lo"]
    df["hypertension"]   = ((df["ap_hi"] >= 140) | (df["ap_lo"] >= 90)).astype(int)
    df["prehypertension"]= (((df["ap_hi"] >= 120) & (df["ap_hi"] < 140)) |
                             ((df["ap_lo"] >= 80) & (df["ap_lo"] < 90))).astype(int)
    df["stage2_htn"]     = ((df["ap_hi"] >= 160) | (df["ap_lo"] >= 100)).astype(int)
    df["lifestyle_risk"] = df["smoke"] + df["alco"] + (1 - df["active"])
    df["age_bmi"]        = df["age_years"] * df["bmi"]
    df["age_bp"]         = df["age_years"] * df["ap_hi"]
    df["chol_gluc"]      = df["cholesterol"] * df["gluc"]
    df["bp_bmi"]         = df["ap_hi"] * df["bmi"]
    df["metabolic_risk"] = (
        (df["bmi"] > 30).astype(int) +
        (df["cholesterol"] > 1).astype(int) +
        (df["gluc"] > 1).astype(int) +
        df["hypertension"]
    )
    return df


# ── Helper: map frontend form values → model inputs ──────────────────
def map_cholesterol(mg_dl: float) -> int:
    """Map mg/dL to ODIR-style 1/2/3 category."""
    if mg_dl < 200:  return 1   # normal
    if mg_dl < 240:  return 2   # above normal
    return 3                     # well above normal

def map_glucose(mg_dl: float) -> int:
    if mg_dl < 100:  return 1
    if mg_dl < 126:  return 2
    return 3

def map_smoking(status: str) -> int:
    return 1 if status.lower() == "current" else 0

def confidence_label(conf: float) -> str:
    if conf >= 0.70: return "High confidence"
    if conf >= 0.50: return "Moderate confidence"
    return "Low confidence — result uncertain"


# ── Image preprocessing ──────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> tf.Tensor:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)       # keep 0-255; EfficientNet rescales
    return tf.expand_dims(arr, axis=0)          # (1, 224, 224, 3)


# ── Endpoints ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),

    # Patient info — sent as individual form fields from React
    age:          float = Form(...),    # years
    gender:       int   = Form(...),    # 1=female, 2=male  (cardio_train convention)
    height:       float = Form(...),    # cm
    weight:       float = Form(...),    # kg
    systolic_bp:  float = Form(...),    # mmHg
    diastolic_bp: float = Form(...),    # mmHg
    cholesterol:  float = Form(...),    # mg/dL  → mapped to 1/2/3
    glucose:      float = Form(...),    # mg/dL  → mapped to 1/2/3
    smoking:      str   = Form(...),    # "never" | "former" | "current"
    alcohol:      int   = Form(0),      # 0 or 1
    active:       int   = Form(1),      # 0 or 1
):
    # ── 1. Image model prediction ──────────────────────────────────
    try:
        img_bytes   = await image.read()
        img_tensor  = preprocess_image(img_bytes)
        img_probs   = image_model.predict(img_tensor, verbose=0)[0]
        img_idx     = int(np.argmax(img_probs))
        img_class   = CLASS_NAMES[img_idx]
        img_conf    = float(img_probs[img_idx])
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Image processing failed: {e}")

    # ── 2. Tabular model prediction ────────────────────────────────
    try:
        patient = {
            "age":         age * 365.25,              # convert years → days
            "gender":      gender,
            "height":      height,
            "weight":      weight,
            "ap_hi":       systolic_bp,
            "ap_lo":       diastolic_bp,
            "cholesterol": map_cholesterol(cholesterol),
            "gluc":        map_glucose(glucose),
            "smoke":       map_smoking(smoking),
            "alco":        alcohol,
            "active":      active,
        }
        df_p   = pd.DataFrame([patient])
        df_p   = engineer_features(df_p)
        X_p    = df_p[FEATURE_COLS]
        X_sc   = scaler.transform(X_p)

        w         = ENSEMBLE_WEIGHTS
        p_xgb     = float(xgb_model.predict_proba(X_p)[:, 1][0])
        p_lgb     = float(lgb_model.predict(X_p)[0])
        p_rf      = float(rf_model.predict_proba(X_p)[:, 1][0])
        p_mlp     = float(mlp_model.predict_proba(X_sc)[:, 1][0])
        p_ens     = (w[0]*p_xgb + w[1]*p_lgb + w[2]*p_rf + w[3]*p_mlp) / sum(w)
        tab_pred  = int(p_ens >= OPTIMAL_THRESHOLD)
        tab_label = "HIGH CVD RISK" if tab_pred == 1 else "LOW CVD RISK"
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Tabular prediction failed: {e}")

    # ── 3. Combined risk decision ──────────────────────────────────
    # Simple fusion: if either model flags high risk → elevated combined risk
    img_risk_score = img_idx           # Low=0, Medium=1, High=2
    tab_risk_score = 2 if tab_pred == 1 else (1 if p_ens >= 0.40 else 0)

    combined_score = round((img_risk_score + tab_risk_score) / 2)
    combined_risk  = CLASS_NAMES[combined_score]

    return JSONResponse({
        # Image model results
        "image_model": {
            "prediction":   img_class,
            "confidence":   round(img_conf, 4),
            "confidence_label": confidence_label(img_conf),
            "probabilities": {
                "Low":    round(float(img_probs[0]), 4),
                "Medium": round(float(img_probs[1]), 4),
                "High":   round(float(img_probs[2]), 4),
            }
        },
        # Tabular ensemble results
        "tabular_model": {
            "prediction":    tab_label,
            "probability":   round(p_ens, 4),
            "threshold_used": OPTIMAL_THRESHOLD,
            "model_breakdown": {
                "XGBoost":     round(p_xgb, 4),
                "LightGBM":    round(p_lgb, 4),
                "RandomForest":round(p_rf,  4),
                "MLP":         round(p_mlp, 4),
            }
        },
        # Combined output shown to the user
        "combined": {
            "risk_level": combined_risk,
            "explanation": (
                f"Retinal image indicates {img_class} risk "
                f"({img_conf:.0%} confidence). "
                f"Clinical data indicates {tab_label.lower()} "
                f"({p_ens:.0%} probability)."
            )
        }
    })
