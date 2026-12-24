"""Regression checks for the saved models and the prediction API."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app
from cvd_pipeline import IMG_SIZE, build_cvd_features, image_risk_score


def test_image_score_orders_classes():
    assert image_risk_score([1, 0, 0]) == 0
    assert image_risk_score([0, 1, 0]) == 0.5
    assert image_risk_score([0, 0, 1]) == 1


def test_prediction_matches_saved_models():
    sample = Path(__file__).resolve().parents[1] / "Testing Images" / "1000_left.jpg"
    patient = dict(age=55, gender=1, height=170, weight=70, systolic_bp=120,
                   diastolic_bp=80, cholesterol=1, glucose=1, smoking=0, alcohol=0, active=1)
    client = TestClient(app.app)
    response = client.post("/predict", data=patient,
                           files={"image": (sample.name, sample.read_bytes(), "image/jpeg")})
    assert response.status_code == 200
    result = response.json()
    with Image.open(sample) as image:
        pixels = np.asarray(image.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    raw = app.image_model.predict(pixels[None] / 255, verbose=0)[0]
    for name, probability in zip(("Low", "Medium", "High"), raw):
        assert result["image_model"]["probabilities"][name] == pytest.approx(float(probability) * 100, abs=0.0051)

    row = build_cvd_features(**patient)
    scores = {
        "xgb": app.cvd_xgb_model.predict_proba(row)[0, 1],
        "lgb": app.cvd_lgb_model.predict(row)[0],
        "mlp": app.cvd_mlp_model.predict_proba(app.cvd_scaler.transform(row))[0, 1],
        "rf": app.cvd_rf_model.predict_proba(row)[0, 1],
    }
    weights = app.cvd_models_cfg["ensemble_weights"]
    tabular = sum(float(scores[k]) * w for k, w in weights.items()) / sum(weights.values())
    assert result["tabular_model"]["confidence"] == round(100 * tabular, 2)
    combined = 60 * (float(raw[2]) + float(raw[1]) / 2) + 40 * tabular
    assert result["combined"]["confidence"] == round(combined, 2)


def test_missing_ensemble_is_unavailable(monkeypatch):
    monkeypatch.setattr(app, "tabular_model", None)
    assert TestClient(app.app).get("/health").status_code == 503
