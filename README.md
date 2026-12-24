# RetinaVision AI — Cardiovascular Disease Risk Prediction

> An end-to-end, research-grade cardiovascular disease (CVD) screening system combining deep
> learning retinal fundus image analysis, a **weighted ensemble of four tabular ML models**,
> multi-layer AI explainability, and automated clinical PDF reporting — served through a modern,
> full-stack web application.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Feature Summary](#3-feature-summary)
4. [Project Structure](#4-project-structure)
5. [Technology Stack](#5-technology-stack)
6. [Prerequisites and Installation](#6-prerequisites-and-installation)
7. [Running the Application](#7-running-the-application)
8. [Pipeline Deep-Dive](#8-pipeline-deep-dive)
9. [Model Files and Fallback Strategy](#9-model-files-and-fallback-strategy)
10. [API Reference](#10-api-reference)
11. [Frontend Architecture](#11-frontend-architecture)
12. [Testing](#12-testing)
13. [Known Issues and Operational Notes](#13-known-issues-and-operational-notes)
14. [Disclaimer](#14-disclaimer)

---

## 1. Project Overview

RetinaVision AI uses the retina as a diagnostic window into cardiovascular health. Trained on
retinal fundus photographs, the system identifies structural and vascular patterns associated
with elevated CVD risk — complemented by a **four-model weighted ensemble** (XGBoost, LightGBM,
MLP, and Random Forest) trained on a cardiovascular disease dataset with 27 engineered clinical
features.

The application is designed as a **decision-support prototype** for research and educational
use. It demonstrates how a modern AI pipeline can be deployed as a practical clinical screening
tool, integrating:

- **Computer vision** — deep learning fundus image analysis and Grad-CAM visual attention heatmaps
- **Ensemble machine learning** — weighted average of XGBoost, LightGBM, MLP, and Random Forest
  on 27 derived cardiovascular risk features with a tuned optimal threshold
- **AI explainability** — deterministic clinical rules, SHAP feature importance, BioGPT LLM
  narrative, and zero-shot NLI clinical diagnosis synthesis
- **Automated reporting** — ReportLab PDF clinical summaries with embedded scans, heatmaps,
  charts, and structured checklists
- **Interactive web interface** — Vite + Three.js 3D animated frontend with glassmorphism design

---

## 2. System Architecture

The application is organized around a strict **two-stage protected pipeline**.
Stage 2 only executes if Stage 1 passes.

```
User Upload (Retinal Image + Clinical Form Data)
            |
            v
+--------------------------------------------------+
|  STAGE 1: Retina Image Validation Gate           |
|  retina_validator.py                             |
|                                                  |
|  Pre-filter (app.py): PIL warm-center check      |
|                                                  |
|  4 independent OpenCV heuristics:                |
|    H1 (weight=0.35) -- Orange/red dominance      |
|    H2 (weight=0.30) -- Circular fill ratio       |
|    H3 (weight=0.20) -- Colour channel spread     |
|    H4 (weight=0.15) -- Dark border fraction      |
|                                                  |
|  composite = weighted sum of heuristic scores    |
|  composite < threshold  --> BLOCKED (HTTP 422)   |
|  composite >= threshold --> PASS                 |
+--------------------------------------------------+
            |
            v
+----------------------------------------------------------------------+
|  STAGE 2: Dual-Modal CVD Risk Prediction (cvd_pipeline.py)          |
|                                                                      |
|  [Image Model -- weight 60%]   [Ensemble Tabular -- weight 40%]     |
|  EfficientNet Keras             XGBoost  · LightGBM                 |
|  Input: 224x224 fundus RGB      MLP      · Random Forest            |
|  Output: Low/Medium/High        Input: 27 CVD risk features         |
|                                 Weighted avg → optimal threshold     |
|            |                              |                          |
|            +--------Weighted Fusion-------+                          |
|            combined = severity*0.60 + tab*0.40                           |
|            HIGH >= 0.72 | MEDIUM >= 0.55 | LOW < 0.55              |
|                                                                      |
|  + gradcam_stub.py: Grad-CAM heatmap overlay (inline, async)        |
+----------------------------------------------------------------------+
            |
            v
+------------------------------------------------------------------+
|  EXPLAINABILITY PIPELINE  (async, called by frontend)           |
|                                                                  |
|  Layer 1 --> rules_engine.py      deterministic, always runs    |
|  Layer 2 --> shap_explainer.py    SHAP, graceful fallback       |
|  Layer 3 --> biogpt_summarizer.py BioGPT LLM, null if N/A      |
|  Layer 4 --> diagnosis_engine.py  zero-shot NLI, rule fallback  |
+------------------------------------------------------------------+
            |
            v
+----------------------------------------------+
|  PDF Report  (report_generator.py)           |
|  ReportLab -- clinic-style multi-page layout |
|  Patient info, risk badge, fundus scan,      |
|  Grad-CAM overlay, SHAP chart,               |
|  Layer 1 checklists, BioGPT narrative        |
+----------------------------------------------+
```

---

## 3. Feature Summary

| Feature | Details |
|---|---|
| **Retina Validation Gate** | 4-heuristic OpenCV weighted confidence scoring. Hard rejects below 100px or mostly-black images. Configurable threshold (default 0.57). |
| **Deep Learning Image Model** | EfficientNet-based Keras model (`cvd_model_best.keras`). Input: 224×224 fundus image. Output: Low/Medium/High softmax probabilities. |
| **Ensemble Tabular Model** | Weighted ensemble of XGBoost, LightGBM, MLP, and Random Forest from `cvd_models/`. Uses `model_config.json` ensemble weights and optimal threshold (0.36). 27-feature CVD engineering pipeline with `RobustScaler`. |
| **Dual-Modal Fusion** | Weighted average: image severity × 0.60 + ensemble tabular confidence × 0.40. Thresholds: High ≥ 0.72, Medium ≥ 0.55. |
| **Grad-CAM Heatmaps** | Visual attention overlays identifying fundus regions that influenced the prediction. Returns base64 PNG inline with `/predict`. |
| **Layer 1 — Clinical Rules** | Deterministic if/elif mapping of BP, cholesterol, glucose, smoking, and activity to at-risk regions, recommended tests, and lifestyle advice. Always succeeds. No ML. |
| **Layer 2 - SHAP** | KernelExplainer for the complete tabular ensemble with a training-median baseline. |
| **Layer 3 — BioGPT Narrative** | Microsoft BioGPT LLM generates a personalised 3–5 sentence clinical narrative. Gracefully returns null if PyTorch/Transformers unavailable. |
| **Layer 4 — Diagnosis Engine** | `facebook/bart-large-mnli` zero-shot NLI scores 8 candidate clinical findings. Rule-based structured HTML fallback. |
| **PDF Report** | ReportLab clinic-style PDF: patient metadata, risk badge, retinal scan, Grad-CAM overlay, SHAP chart, Layer 1 checklists, BioGPT paragraph. |
| **3D Web Frontend** | Vite + Three.js 1500-particle WebGL canvas, glassmorphism UI, 4-step screening wizard, live validation feedback, dark/light theme. |

---

## 4. Project Structure

```
CVD web integration/
|
+-- backend/
|   +-- app.py                   FastAPI entry point (v3.0.0)
|   |                            CORS, model loading (ensemble + image), all route definitions
|   |
|   +-- cvd_pipeline.py          Two-stage prediction pipeline
|   |                            build_cvd_features() [27-feature ensemble vector]
|   |                            build_framingham_features() [19-feature legacy vector]
|   |                            CVDEnsemble.predict_proba() [weighted XGB+LGB+MLP+RF]
|   |                            validate_uploaded_image(), predict_cvd()
|   |
|   +-- retina_validator.py      Stage 1 fundus gate
|   |                            4 OpenCV heuristics (H1-H4), composite score, RetinaValidationResult
|   |
|   +-- rules_engine.py          Layer 1 deterministic clinical rules engine
|   |                            BP/cholesterol/glucose/smoking -> at_risk_regions, tests, advice
|   |
|   +-- shap_explainer.py        Layer 2 SHAP per-patient feature explainer
|   |                            TreeExplainer / KernelExplainer, Matplotlib bar chart, fallback
|   |
|   +-- biogpt_summarizer.py     Layer 3 BioGPT medical narrative generator
|   |                            microsoft/biogpt, structured fallback summary
|   |
|   +-- diagnosis_engine.py      Layer 4 clinical diagnosis synthesis
|   |                            facebook/bart-large-mnli NLI, rule-based HTML fallback
|   |
|   +-- gradcam_stub.py          Grad-CAM heatmap generator
|   |                            Auto-detects EfficientNet layer, jet colourmap overlay, base64 PNG
|   |
|   +-- report_generator.py      ReportLab PDF generator
|   |                            Risk badge, fundus + heatmap images, SHAP chart, checklists
|   |
|   +-- test_retina_validator.py  Pytest suite (6 test cases)
|   +-- verify_predict.py         End-to-end smoke test script
|   +-- requirements.txt          Python dependencies
|
+-- frontend/
|   +-- index.html               SPA template
|   |                            3D canvas, nav, hero, how-it-works, 4-step wizard, results panel
|   |
|   +-- main.js                  Application logic (~1536 lines)
|   |                            Three.js particle background, form state machine,
|   |                            validation flow, predict + Grad-CAM, async explain + diagnosis, PDF download
|   |
|   +-- style.css                Glassmorphism design system (~52KB)
|   |                            CSS custom properties, keyframe animations, risk badge styles
|   |
|   +-- src/api.js               HTTP client helpers
|   +-- vite.config.js           Vite dev server (Cloudflare Tunnel host allowlist)
|   +-- package.json             Deps: Vite ^8.0.4, Three.js ^0.183.2
|   +-- test-predict.html        Standalone form for direct endpoint testing
|
+-- cvd_models/                  Ensemble tabular models (active)
|   +-- model_config.json        Feature columns (27), ensemble weights, optimal threshold (0.36)
|   +-- robust_scaler.pkl        RobustScaler fitted on training data
|   +-- xgb_cvd_model.json       XGBoost classifier (AUC ~0.806)
|   +-- lgb_cvd_model.txt        LightGBM booster  (AUC ~0.807)
|   +-- mlp_cvd_model.pkl        MLP classifier     (AUC ~0.804)
|   +-- rf_cvd_model.pkl         Random Forest      (AUC ~0.802)
|
+-- tabular_model_outputs/       Legacy single-model outputs (kept for reference)
|   +-- tabular_best_model.pkl   LogisticRegression (sklearn 1.6.1)
|   +-- tabular_scaler.pkl       StandardScaler
|   +-- tabular_feature_cols.pkl 19 Framingham feature names
|
+-- cvd_model_best.keras         EfficientNet image model (~18MB)
+-- CVD_Risk_Prediction_Retinal_Images.ipynb  Training notebook
+-- debug_models.py              Model introspection script
+-- README.md
```

---

## 5. Technology Stack

### Backend

| Component | Technology |
|---|---|
| API Framework | FastAPI (Python 3.11) with Uvicorn ASGI server |
| Deep Learning | TensorFlow 2.x / Keras — EfficientNet image model |
| Ensemble Tabular ML | XGBoost · LightGBM · Scikit-Learn MLP · Random Forest + RobustScaler |
| SHAP Explainability | SHAP library — TreeExplainer, KernelExplainer |
| NLP / LLM | HuggingFace Transformers — microsoft/biogpt, facebook/bart-large-mnli |
| Computer Vision | OpenCV, Pillow |
| Numerical Computing | NumPy, Pandas |
| PDF Generation | ReportLab |
| Additional | Matplotlib, sacremoses, joblib |

### Frontend

| Component | Technology |
|---|---|
| Build Tool | Vite ^8.0.4 |
| Language | Vanilla JavaScript (ES Modules) |
| 3D Graphics | Three.js ^0.183.2 — WebGL particle canvas |
| Styling | Custom CSS — glassmorphism, CSS custom properties, keyframe animations |
| Typography | Google Fonts — Inter, Outfit |
| Tunnel Support | Cloudflare Tunnel (vite.config.js allowedHosts) |

---

## 6. Prerequisites and Installation

### System Requirements

- **Python 3.11** (required — Python 3.12+ may have package compatibility issues on Windows)
- **Node.js 20.19+ (20.x) or 22.12+** and npm
- Git (optional)

> **Windows note:** Python 3.13 from the Windows Store may be present but lacks required native
> packages. Use Python 3.11 and the project virtual environment.

### Backend Setup

```powershell
cd "CVD web integration"

# Create an environment only on a fresh checkout.
if (-not (Test-Path .\.venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
.\.venv\Scripts\Activate.ps1

cd backend
python -m pip install -r requirements.txt
```

**requirements.txt contents:**

```
fastapi          uvicorn          python-multipart
tensorflow       pillow           numpy
pandas           scikit-learn==1.6.1     xgboost
lightgbm         joblib           opencv-python
shap             matplotlib       transformers
torch            sacremoses       reportlab
setuptools>=77.0.3  pytest        httpx
```

### Frontend Setup

```powershell
cd frontend
npm install
```

---

## 7. Running the Application

### Step 1 — Start the Backend API Server

```powershell
cd backend

# Required on Windows to prevent cp1252 encoding errors
$env:PYTHONIOENCODING = 'utf-8'

..\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001
```

**Models loaded at startup:**

- TensorFlow image model from `../cvd_model_best.keras`
- Ensemble tabular models from `../cvd_models/`:
  - `xgb_cvd_model.json` (XGBoost)
  - `lgb_cvd_model.txt` (LightGBM)
  - `mlp_cvd_model.pkl` (MLP)
  - `rf_cvd_model.pkl` (Random Forest)
  - `robust_scaler.pkl` + `model_config.json`
- BioGPT (`microsoft/biogpt`) — Layer 3
- Diagnosis Engine (`facebook/bart-large-mnli`) — Layer 4

Prediction requires all core models. Optional text models retain their fallbacks.

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8001/health` | API health check |
| `http://127.0.0.1:8001/docs` | Interactive Swagger UI |
| `http://127.0.0.1:8001/redoc` | ReDoc API documentation |

### Step 2 — Start the Frontend Dev Server

```powershell
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## 8. Pipeline Deep-Dive

### Stage 1 — Retina Image Validation Gate

**File:** `backend/retina_validator.py`

Every image upload must pass Stage 1 before CVD inference runs. The gate prevents the
prediction pipeline from executing on unrelated images such as X-rays, documents, or ordinary
photographs.

#### Hard Rejects (before heuristics)

- Image dimensions below 100×100 pixels
- Active (non-black) pixels below 5% of total frame area
- File cannot be decoded by OpenCV (label: "unreadable")

#### Four-Heuristic Scoring

| Heuristic | Weight | What it measures | Ideal signal |
|---|---|---|---|
| H1 — Orange/red dominance | 0.35 | Fraction of active pixels with warm HSV hue (0-25 or 155-180) | 0.6 – 1.0 |
| H2 — Circular fill ratio | 0.30 | Active pixel count vs. area of 90th-percentile-radius circle | ~0.78 |
| H3 — Colour channel spread | 0.20 | Max mean absolute difference between R-G and G-B channels | diff > 20 |
| H4 — Dark border fraction | 0.15 | Fraction of all pixels that are near-black | 0.10 – 0.50 |

Composite score = sum(weight × heuristic_score for each H)

#### Threshold Reference

Set `RETINA_THRESHOLD` in `backend/app.py` or override per-request with the `threshold` form field.

| Value | Behaviour |
|---|---|
| 0.50 | Permissive — accepts most fundus images including low quality |
| **0.57** | **Current default** |
| 0.60 | Documented recommended default |
| 0.70+ | Strict — rejects borderline or low-quality images |

#### Output Dataclass

```python
@dataclass
class RetinaValidationResult:
    is_retina:  bool               # True if composite >= threshold
    confidence: float              # Composite score 0.0 to 1.0
    threshold:  float              # Threshold used
    label:      str                # "retina" | "non-retina" | "unreadable"
    message:    str                # Human-readable explanation
    scores:     Dict[str, float]   # Per-heuristic score breakdown
```

---

### Stage 2 — Dual-Modal Risk Prediction

**File:** `backend/cvd_pipeline.py`

#### Image Model

- **Architecture:** EfficientNet-based Keras model
- **Input:** 224×224 RGB fundus image (float32, 0.0–1.0)
- **Output:** 3-class softmax probabilities mapped to Low, Medium, High
- **Confidence:** The winning class probability as a percentage. All three probabilities are returned.

#### Ensemble Tabular Model

- **Models:** XGBoost · LightGBM · MLP · Random Forest (all from `cvd_models/`)
- **Scaler:** RobustScaler for the MLP. All three tree models use unscaled features.
- **Configuration:** `model_config.json` defines per-model AUC-based ensemble weights and the
  tuned optimal classification threshold (0.36)
- **Ensemble strategy:** Weighted average of predicted positive probabilities:

```python
prob = (xgb_prob * w_xgb + lgb_prob * w_lgb + mlp_prob * w_mlp + rf_prob * w_rf) / sum(weights)
risk = "High" if prob >= 0.36 else "Low"
```

- All four model outputs are required.

#### Ensemble Feature Engineering (`build_cvd_features`)

The 11 patient inputs produce 27 features. Only the MLP receives scaled values.

| Feature | Derivation |
|---|---|
| `age` (days) | age × 365.25 (original dataset format) |
| `gender` | Direct form input (1 = female, 2 = male) |
| `height` | Direct (cm) |
| `weight` | Direct (kg) |
| `ap_hi` | Systolic BP (mmHg) |
| `ap_lo` | Diastolic BP (mmHg) |
| `cholesterol` | Direct category (1/2/3) |
| `gluc` | Direct category (1/2/3) |
| `smoke` | Direct (0/1) |
| `alco` | Direct (0/1) |
| `active` | Direct (0/1) |
| `age_years` | age (years) |
| `age_decade` | floor(age / 10) |
| `bmi` | weight / (height/100)² |
| `bmi_category` | 0=underweight, 1=normal, 2=overweight, 3=obese |
| `pulse_pressure` | systolic_bp − diastolic_bp |
| `map` | diastolic_bp + pulse_pressure / 3 |
| `bp_ratio` | systolic_bp / diastolic_bp |
| `hypertension` | 1 if SBP ≥ 140 or DBP ≥ 90 |
| `prehypertension` | 1 if SBP 130–139 or DBP 85–89 |
| `stage2_htn` | 1 if SBP ≥ 160 or DBP ≥ 100 |
| `lifestyle_risk` | smoking + alcohol + (1 − active) |
| `age_bmi` | age × BMI |
| `age_bp` | age × systolic_bp |
| `chol_gluc` | cholesterol × glucose |
| `bp_bmi` | systolic_bp × BMI |
| `metabolic_risk` | Count cholesterol > 1, glucose > 1, hypertension and BMI >= 30 |

The saved LightGBM model records a 0-4 range for metabolic_risk. The indicators
are inferred. Confirm the formulas against the original training code.

#### Fusion Formula

```python
# Ordinal research score. The midpoint and thresholds lack clinical validation.
image_severity = p_high + 0.5 * p_medium
combined_score = (image_severity * 0.60) + (tabular_confidence * 0.40)

if   combined_score >= 0.72:  final_risk = "High"
elif combined_score >= 0.55:  final_risk = "Medium"
else:                          final_risk = "Low"
```

---

### Explainability Layers

All four layers are invoked **asynchronously** by the frontend after the `/predict` response
is received, ensuring they never block the primary result display.

#### Layer 1 — Clinical Rules Engine (rules_engine.py)

Fully deterministic, zero-ML. Maps patient biometrics and the fused risk level to structured
clinical guidance. **Always succeeds.**

Clinical rules summary:

- SBP ≥ 160 or DBP ≥ 100 — Urgent hypertensive cardiovascular risk + urgent follow-up
- SBP ≥ 140 or DBP ≥ 90  — Hypertensive risk + ophthalmic evaluation
- Cholesterol ≥ 240        — Atherosclerotic/vascular risk + lipid panel
- Cholesterol ≥ 200        — Elevated cholesterol risk + risk stratification
- Glucose ≥ 126            — Diabetic retinopathy risk + HbA1c test
- Glucose ≥ 100            — Prediabetes risk + screening
- Smoking = 1              — Smoking-associated vascular injury risk
- Active = 0               — Physical activity recommendation
- Risk level HIGH          — Urgent ophthalmology referral + OCT imaging

Returns: `at_risk_regions`, `recommended_tests`, `lifestyle_advice`, `disclaimer`

#### Layer 2 — SHAP Feature Explainability (shap_explainer.py)

Computes per-patient Shapley values quantifying each clinical feature's contribution to the
predicted risk score.

KernelExplainer evaluates the same four-model tabular ensemble used in prediction.
It uses training medians as a reference. If SHAP fails, the chart is unavailable.

**Matplotlib bar chart:**
- Horizontal bars sorted by absolute SHAP magnitude
- Red = positive contribution (increases risk), Green = negative (decreases risk)
- Bar annotations include raw patient feature values
- Chart header: predicted risk level + probability + base rate
- Encoded as base64 PNG for frontend and PDF embedding

#### Layer 3 — BioGPT Medical Narrative (biogpt_summarizer.py)

Loads `microsoft/biogpt` once at server startup. Generates a personalised 3–5 sentence
clinical narrative constrained to patient-provided facts — no invented diagnoses or
medication orders.

Prompt includes: age, gender, systolic BP, diastolic BP, cholesterol category, glucose
category, smoking status, and predicted fused risk level.

**Deterministic fallback** (always available without PyTorch/Transformers): A structured
template paragraph identifying the patient's risk classification, key contributing biometric
factors, and a standard monitoring recommendation.

#### Layer 4 — Diagnosis Engine (diagnosis_engine.py)

Uses `facebook/bart-large-mnli` zero-shot-classification to score 8 candidate findings:

- hypertensive retinopathy
- diabetic retinopathy
- atherosclerotic vascular disease
- cardiac arrhythmia risk
- metabolic syndrome
- smoking-related vascular damage
- sedentary lifestyle cardiovascular risk
- normal cardiovascular profile

Assembles structured HTML combining affected anatomical regions (Left Ventricle, Aorta,
Coronary Arteries, Retinal Vessels), recommended tests, and lifestyle interventions.

**Rule-based fallback:** Maps BP, cholesterol, and glucose thresholds to specific organ risks
when the NLI model is unavailable.

---

### PDF Report Generation (report_generator.py)

Clinic-style PDF using ReportLab. All layer data is passed pre-computed — no models
re-execute during report generation.

**Report sections:**
1. Header — Clinic name, report date, patient name and ID
2. Risk Assessment Badge — colour-coded tile: red (High), amber (Medium), green (Low)
3. Retinal Images — original fundus photograph and Grad-CAM heatmap overlay side by side
4. SHAP Feature Chart — embedded Matplotlib bar chart
5. Clinical Guidance — Layer 1 at-risk regions, recommended tests, lifestyle advice tables
6. Clinical Narrative — BioGPT or deterministic summary paragraph
7. Footer — Medical disclaimer + optional reviewing clinician signature block

---

## 9. Model Files and Fallback Strategy

The Keras model, scaler, config and all four tabular models are required.
If any fail to load, /health returns 503 and prediction is unavailable.

| File | Directory | Status | Fallback When Absent |
|---|---|---|---|
| HuggingFace BioGPT weights | HF cache | Optional | Deterministic structured summary |
| HuggingFace BART MNLI weights | HF cache | Optional | Rule-based HTML diagnosis |

Successful predictions report the TensorFlow image backend.

> **Ensemble partial failure:** If only some ensemble members load successfully, the weighted
> average is computed over available members only. The system requires at least one member to
> produce a tabular result.

---

## 10. API Reference

### GET /health

Returns system status and active model backend.

**Response:**
```json
{"status": "ok", "model_backend": "tensorflow"}
```

---

### POST /validate-retina

Validates whether an uploaded image is a genuine retinal fundus photograph.
Call immediately after file selection, before displaying the patient data form.

**Form fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `image` | File | Yes | JPEG or PNG file |
| `threshold` | float | No | Minimum confidence to pass (default 0.57) |

**HTTP 200 — Passed:**
```json
{
  "valid": true,
  "label": "retina",
  "confidence": 0.592,
  "threshold": 0.57,
  "message": "Image confirmed as retinal fundus photograph (confidence 59.2%).",
  "scores": {
    "orange_ratio": 0.873, "fill_ratio": 0.801, "dark_fraction": 0.241,
    "rg_diff": 18.4, "gb_diff": 22.1,
    "h1_color": 0.941, "h2_circular": 0.957,
    "h3_not_gray": 0.900, "h4_dark_border": 0.971,
    "active_fraction": 0.759
  }
}
```

**HTTP 422 — Failed:**
```json
{
  "valid": false, "label": "non-retina", "confidence": 0.21, "threshold": 0.57,
  "message": "This does not appear to be a retinal fundus photograph (21.0%). Weakest signal: colour dominance.",
  "scores": {}
}
```

---

### POST /predict

Runs the full two-stage pipeline: retina gate + dual-modal prediction + Grad-CAM overlay.

**Form fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `image` | File | Yes | Retinal fundus image (JPEG/PNG) |
| `age` | float | Yes | Age in years |
| `gender` | int | Yes | 1 = female, 2 = male |
| `height` | float | Yes | Height in centimetres |
| `weight` | float | Yes | Weight in kilograms |
| `systolic_bp` | float | Yes | Systolic BP (mmHg) |
| `diastolic_bp` | float | Yes | Diastolic BP (mmHg) |
| `cholesterol` | int | Yes | 1 = normal, 2 = above normal, 3 = well above normal |
| `glucose` | int | Yes | 1 = normal, 2 = above normal, 3 = well above normal |
| `smoking` | int | No | 0 = no (default), 1 = yes |
| `alcohol` | int | No | 0 = no (default), 1 = yes |
| `active` | int | No | 0 = no, 1 = yes (default) |
| `threshold` | float | No | Retina validation threshold (default 0.57) |

**HTTP 200 response:**
```json
{
  "image_model": {"risk": "High", "confidence": 58.7,
                  "probabilities": {"Low": 20.65, "Medium": 20.65, "High": 58.7}},
  "tabular_model": {"risk": "High", "confidence": 73.4},
  "combined": {"risk": "Medium", "confidence": 70.78},
  "validation": {"valid": true, "label": "retina", "confidence": 0.592,
                 "threshold": 0.57, "message": "...", "scores": {}},
  "gradcam_overlay_base64": "iVBORw0KGgo...",
  "model_backend": "tensorflow"
}
```

> `tabular_model.confidence` is the weighted ensemble probability × 100 from XGB + LGB + MLP + RF.

**HTTP 422 — Retina gate failure:**
```json
{
  "detail": {"stage": "retina_validation", "label": "non-retina",
             "confidence": 0.21, "threshold": 0.57,
             "message": "This does not appear to be a retinal fundus photograph..."}
}
```

---

### POST /api/explain

Runs Layers 1, 2, and 3. Call asynchronously after /predict returns.

**JSON body:**
```json
{
  "inputs": {
    "age": 58, "gender": 1, "height": 162, "weight": 72,
    "systolic_bp": 145, "diastolic_bp": 92,
    "cholesterol": 2, "glucose": 1, "smoking": 0, "alcohol": 0, "active": 1
  },
  "risk_level": "High",
  "risk_prob": 64.6
}
```

**Response:**
```json
{
  "layer1_rules": {
    "at_risk_regions": ["Cardiovascular/hypertensive risk"],
    "recommended_tests": ["Ophthalmic evaluation", "Lipid panel"],
    "lifestyle_advice": ["Reduce sodium intake"],
    "disclaimer": "This is a decision-support tool..."
  },
  "layer2_shap": {
    "chart_base64": "iVBORw0KGgo...",
    "feature_contributions": [{"feature": "sysBP", "value": 0.142}],
    "method": "shap",
    "model_backend": "tensorflow"
  },
  "layer3_biogpt_summary": "The patient is a 58-year-old female whose CVD risk is classified as High..."
}
```

Layer 2 and Layer 3 failures return `null` for their respective fields without
breaking the overall response.

---

### POST /api/diagnosis

Runs Layer 4 — structured clinical diagnosis engine. Returns HTML-formatted content.

**JSON body:**
```json
{
  "inputs": {"systolic_bp": 145, "diastolic_bp": 92, "cholesterol": 2,
             "glucose": 1, "smoking": 0, "active": 1, "age": 58, "gender": 1},
  "risk_level": "High",
  "image_confidence": 58.7,
  "tabular_confidence": 73.4,
  "layer1": {}
}
```

**Response:**
```json
{
  "diagnosis": "<b>Left Ventricle</b><br>Left ventricular hypertrophy due to sustained high blood pressure..."
}
```

---

### POST /api/report/generate

Generates a downloadable PDF clinical report. No models are re-executed.

**JSON body:**
```json
{
  "patient": {"name": "Jane Doe", "id": "PT-00123", "risk_level": "High"},
  "layer1": {
    "at_risk_regions": ["Cardiovascular/hypertensive risk"],
    "recommended_tests": ["Ophthalmic evaluation"],
    "lifestyle_advice": ["Reduce sodium intake"],
    "disclaimer": "..."
  },
  "layer3_summary": "The patient is a 58-year-old female...",
  "heatmap_base64": "iVBORw0KGgo...",
  "retina_base64": "iVBORw0KGgo...",
  "clinical_summary": "..."
}
```

**Response:** `application/pdf` download named `CVD_Report_Jane_Doe.pdf`

---

## 11. Frontend Architecture

**Entry point:** `frontend/index.html` + `frontend/main.js`

Single-page application built with Vite. The JavaScript is organised as a state machine
driving the multi-step screening wizard.

### Screening User Flow

```
Landing Page (Hero)
    |
    v
Upload Retinal Image
    |-- Client-side: type (JPG/PNG), size <= 10MB
    |-- POST /validate-retina -> confidence + per-heuristic score breakdown
    |
    v (passes gate)
Patient Data Wizard
    Step 1: Demographics    -- age, gender, height, weight
    Step 2: Clinical Vitals -- systolic BP, diastolic BP
    Step 3: Clinical Markers -- cholesterol, glucose
    Step 4: Lifestyle       -- smoking, alcohol, physical activity
    |
    v
POST /predict
    -> Risk badge (Low / Medium / High with colour coding)
    -> Confidence meters (image model, ensemble tabular, combined)
    -> Grad-CAM heatmap overlay on original fundus scan
    |
    v (async, non-blocking)
POST /api/explain
    -> Layer 1 clinical checklist panels
    -> Layer 2 SHAP feature contribution bar chart
    -> Layer 3 BioGPT clinical narrative paragraph

POST /api/diagnosis
    -> Layer 4 structured HTML diagnosis block
    |
    v
Download PDF
    -> POST /api/report/generate -> CVD_Report_[Name].pdf
```

### Results Display

The summary panel shows three model outputs.

| Label | Source |
|---|---|
| Image Model | Winning class probability from EfficientNet |
| Ensemble Model (XGB·LGB·MLP·RF) | Weighted ensemble probability from `cvd_models/` |
| Fused Risk | Combined score with risk badge (Low / Medium / High) |

### Three.js 3D Background

`main.js` initialises a WebGL particle system with 1,500 particles in an 80-unit cubic volume.
Colour palette: cyan (#00f0ff), violet (#7c3aed), lavender (#a78bfa), teal (#34d399),
pink (#f472b6). The camera orbits slowly, creating a parallax depth effect behind all UI panels.

### Theme System

The dark/light toggle sets a `data-theme` attribute on `<html>`. CSS custom properties
cascade through all components. Dark mode (default) uses base colour #0a0a0f. Light mode
uses off-white surfaces.

---

## 12. Testing

### Automated Unit Tests

Pytest suite for validation and prediction:

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

| Test case | What it verifies |
|---|---|
| `test_valid_retina_passes_default_threshold` | Synthetic orange disc on black must pass at 0.60 |
| `test_non_retina_plain_image_fails` | Plain grey rectangle must fail |
| `test_low_confidence_blocked_at_strict_threshold` | Valid fundus at threshold 0.95 must fail |
| `test_unreadable_bytes_returns_unreadable_label` | Random bytes must return label = "unreadable" and confidence = 0.0 |
| `test_threshold_is_configurable` | Same image passes at 0.30 and fails at 0.95 |
| `test_validate_retina_endpoint_honors_threshold_from_form` | FastAPI TestClient: HTTP 422 at threshold 0.95 |

### Manual Integration Testing

- `frontend/test-predict.html` — standalone HTML form for posting directly to /predict
  without the full frontend stack
- `backend/verify_predict.py` — Python smoke test script for programmatic pipeline testing

---

## 13. Known Issues and Operational Notes

| Issue | Details and Workaround |
|---|---|
| **Windows encoding crash** | Set `PYTHONIOENCODING=utf-8` before uvicorn. Without it, non-ASCII characters in transformer output cause UnicodeEncodeError (Windows cp1252). |
| **Port 8000 in TIME_WAIT** | Windows TCP sockets linger in TIME_WAIT after restarts. Use port 8001 to avoid `[WinError 10048] Address already in use`. |
| **RF model load time** | `rf_cvd_model.pkl` is ~45MB. First startup takes a few extra seconds to deserialise. Subsequent runs are unaffected. |
| **BioGPT first-run download** | microsoft/biogpt downloads ~1.5GB on first startup. Set HF_HOME or TRANSFORMERS_CACHE to control the cache location. |
| **API address** | VITE_API_BASE_URL overrides the default http://127.0.0.1:8001 when building or starting Vite. |
| **SHAP KernelExplainer speed** | Non-tree models trigger KernelExplainer, which can take 5–15 seconds. The frontend calls /api/explain asynchronously so it does not block the main result. |
| **Ensemble load** | A missing member makes prediction unavailable. Use scikit-learn 1.6.1 for the saved artifacts. |

---

## 14. Disclaimer

**RetinaVision AI is a research prototype developed for educational and demonstration purposes only.**

It is not validated for clinical diagnostic use and must not be used as a substitute for
professional medical diagnosis, clinical judgment, or treatment decisions. All predictions,
risk assessments, and recommendations produced by this system are decision-support outputs
derived from statistical models and should be interpreted only by qualified healthcare
professionals in conjunction with a full clinical evaluation.

The cardiovascular risk features used in the tabular ensemble are derived from population-level
statistical associations and may not be representative of all patient demographics, ethnicities,
or geographic populations. Model performance has not been evaluated against independent external
clinical cohorts.
