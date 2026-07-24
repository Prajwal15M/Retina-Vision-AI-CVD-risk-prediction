# RetinaVision AI — CVD Risk Prediction

## Overview
RetinaVision AI is a full-stack cardiovascular disease screening prototype that combines:

- a retinal fundus image validation stage
- a trained CVD image model for image-based risk assessment
- a tabular model for clinical and lifestyle features
- a multi-layer explainability pipeline (rules, SHAP, BioGPT)
- a PDF report generator

The app uses a two-stage pipeline:

1. Stage 1 — validate that the uploaded image is a retinal fundus photograph
2. Stage 2 — run the CVD risk prediction workflow only if validation passes

After prediction, a separate `/api/explain` call runs explainability layers asynchronously so they never block the main result.

## What the project includes
- a FastAPI backend with a protected prediction flow
- a modular pipeline layer for validation and inference
- multi-layer explainability: deterministic rules (Layer 1), SHAP (Layer 2), BioGPT narrative (Layer 3)
- a PDF report generator combining all three layers
- a frontend upload form with retina-gate validation feedback and explain-layer rendering
- automated tests for the validation component

## Project structure
```text
CVD web integration/
├── backend/
│   ├── app.py                    # FastAPI entry point (v3.0.0)
│   ├── cvd_pipeline.py           # Two-stage validation + prediction pipeline
│   ├── retina_validator.py       # OpenCV-based retina-image validator
│   ├── rules_engine.py           # Layer 1 — deterministic clinical rules
│   ├── shap_explainer.py         # Layer 2 — SHAP per-patient explanation
│   ├── biogpt_summarizer.py      # Layer 3 — BioGPT narrative summary
│   ├── gradcam_stub.py           # Generates Grad-CAM visual heatmaps for image model
│   ├── report_generator.py       # ReportLab PDF report generator
│   ├── api_explain.py            # Async helper for explain layers
│   ├── test_retina_validator.py
│   └── requirements.txt
├── frontend/
│   ├── index.html                # Multi-step form with steppers + dropdowns
│   ├── main.js                   # Upload flow, validation UI, explain rendering, PDF download
│   ├── src/api.js                # Frontend API helpers
│   └── style.css
├── image model/
│   └── models/
├── tabular_model_outputs/
│   ├── tabular_best_model.pkl    # LogisticRegression (sklearn 1.6.1)
│   ├── tabular_scaler.pkl        # StandardScaler
│   └── tabular_feature_cols.pkl  # 19 Framingham features
├── cvd_model_best.keras
└── README.md
```

## Requirements
Python dependencies are listed in `backend/requirements.txt`.

Install them with:

```bash
cd backend
py -3.11 -m pip install -r requirements.txt
```

Frontend dependencies:

```bash
cd frontend
npm install
```

## Run the backend

```bash
cd backend
set PYTHONIOENCODING=utf-8
py -3.11 -m uvicorn app:app --host 0.0.0.0 --port 8001
```

The API docs will be available at:
- http://127.0.0.1:8001/docs

## Run the frontend

```bash
cd frontend
npm run dev
```

Open the app at:
- http://localhost:5173

## Python version
Use Python 3.11. Python 3.13 (Windows Store) is present on this machine but lacks required packages.

```bash
py -3.11 --version
```

## Model files
The backend expects the following files:

- `cvd_model_best.keras` at the project root
- `tabular_model_outputs/tabular_best_model.pkl`
- `tabular_model_outputs/tabular_scaler.pkl`
- `tabular_model_outputs/tabular_feature_cols.pkl`

If the tabular files are missing, the backend falls back to heuristic scoring.

The tabular model is a LogisticRegression trained on the Framingham Heart Study dataset with 19 features. Cholesterol and glucose are categorical inputs (1/2/3) mapped to mg/dL midpoints internally.

## Retina image validation
The upload flow is protected by a retina-validation gate before any CVD model inference runs.

### Validation stages
- Client-side checks:
  - file type must be JPG/PNG
  - file size must be <= 10MB
- Server-side checks:
  - image must be decodable
  - image must look like a retinal fundus photograph
  - confidence must exceed the configured threshold

The threshold is configurable in `backend/app.py` (`RETINA_THRESHOLD`). Typical values:
- 0.50 — permissive
- 0.60 — balanced default
- 0.70+ — strict

## Explainability and Diagnosis
After `/predict` returns, the frontend calls `/api/explain` and `/api/diagnosis` asynchronously. The layers run independently:

- Layer 1 (rules_engine.py) — deterministic clinical guidance based on BP, cholesterol, glucose, smoking, activity. Always succeeds.
- Layer 2 (shap_explainer.py) — SHAP per-patient feature contributions. Accurately scales inputs to generate visual charts. Returns a base64 chart + raw values. Falls back gracefully if SHAP is unavailable.
- Layer 3 (biogpt_summarizer.py) — BioGPT narrative summary. Loaded once at startup. Returns `null` if transformers/torch are unavailable.
- Layer 4 (diagnosis_engine.py) — Structured clinical diagnosis generator mapping inputs to affected regions, recommended tests, and lifestyle advice. Outputs structured HTML.

## PDF report
`POST /api/report/generate` accepts already-computed Layer 1/2/3 data and returns a PDF download. The SHAP chart is passed as base64 in the request body so the server can embed it without re-running the model.

## API endpoints

### GET /health
Returns backend status and active model backend.

### POST /validate-retina
Validates whether the uploaded image is a retinal fundus photograph.

Form fields:
- `image`: file
- `threshold`: float (optional, default 0.60)

Example response:
```json
{
  "valid": true,
  "label": "retina",
  "confidence": 0.719,
  "threshold": 0.6,
  "message": "Image confirmed as retinal fundus photograph (confidence 71.9%).",
  "scores": {
    "orange_ratio": 1.0,
    "fill_ratio": 1.111,
    "dark_fraction": 0.442
  }
}
```

### POST /predict
Runs the protected retina-gated fusion prediction. The retina gate runs first — prediction only proceeds if validation passes.

Form fields:
- `image`: file
- `age`: float
- `gender`: int (1 = male, 2 = female)
- `height`: float (cm)
- `weight`: float (kg)
- `systolic_bp`: float
- `diastolic_bp`: float
- `cholesterol`: int (1 = normal, 2 = above normal, 3 = well above normal)
- `glucose`: int (1 = normal, 2 = above normal, 3 = well above normal)
- `smoking`: int (0 = no, 1 = yes)
- `alcohol`: int (0 = no, 1 = yes)
- `active`: int (0 = no, 1 = yes)
- `threshold`: float (optional)

Example response:
```json
{
  "image_model": {
    "risk": "High",
    "confidence": 92.5,
    "probabilities": { "Low": 5.0, "Medium": 2.5, "High": 92.5 }
  },
  "tabular_model": {
    "risk": "High",
    "confidence": 88.2
  },
  "combined": {
    "risk": "High",
    "confidence": 90.8
  },
  "validation": {
    "valid": true,
    "label": "retina",
    "confidence": 0.719
  },
  "gradcam_overlay_base64": null,
  "model_backend": "tensorflow"
}
```

Note: `gradcam_overlay_base64` contains the generated visual heatmap base64 string. Call `/api/explain` separately for SHAP and BioGPT.

### POST /api/explain
Runs inference-time explainability layers after `/predict`. Designed to be called asynchronously from the frontend.

Body (JSON):
```json
{
  "inputs": {
    "age": 55, "gender": 1, "height": 175, "weight": 80,
    "systolic_bp": 140, "diastolic_bp": 90,
    "cholesterol": 2, "glucose": 1,
    "smoking": 1, "alcohol": 0, "active": 0
  },
  "risk_level": "High"
}
```

Returns `layer1_rules`, `layer2_shap`, `layer3_biogpt_summary`. Layer 2 and Layer 3 failures return `null` without breaking the response.

### POST /api/report/generate
Generates a PDF report combining Layer 1/2/3. Does not re-run the models.

Body (JSON):
```json
{
  "patient":        { "name": "...", "id": "...", "risk_level": "High" },
  "layer1":         { "at_risk_regions": [], "recommended_tests": [], "lifestyle_advice": [], "disclaimer": "" },
  "layer3_summary": "...",
  "chart_base64":   "..."
}
```

Returns a PDF file download.

## Tabular model features
The tabular model uses 19 Framingham Heart Study features:

```
male, age, education, currentSmoker, cigsPerDay, BPMeds,
prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, diaBP,
BMI, heartRate, glucose, pulse_pressure, smoker_intensity,
chol_age_ratio, hyp_diabetes
```

Form inputs are mapped to this feature vector internally by `build_framingham_features()` in `cvd_pipeline.py`.

## Testing
Run the validation tests with:

```bash
cd backend
py -3.11 -m pytest test_retina_validator.py -v
```

## Known issues
- sklearn version mismatch: tabular model was saved with sklearn 1.6.1. Running on a newer version produces `InconsistentVersionWarning` but predictions still work.
- Windows terminal encoding: `PYTHONIOENCODING=utf-8` must be set before starting uvicorn to avoid cp1252 crashes on non-ASCII characters.
- Port 8000 may be stuck in TIME_WAIT on Windows — use port 8001.

## Notes
- This project is intended for research and demonstration purposes.
- Predictions should not be used as a substitute for professional medical diagnosis.
