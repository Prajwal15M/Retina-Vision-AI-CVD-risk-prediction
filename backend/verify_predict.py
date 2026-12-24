"""Exercise a running local API with a bundled image and synthetic form values."""
from pathlib import Path

import httpx


def main():
    sample = Path(__file__).resolve().parents[1] / "Testing Images" / "1000_left.jpg"
    files = {"image": (sample.name, sample.read_bytes(), "image/jpeg")}
    data = dict(age=55, gender=1, height=170, weight=70, systolic_bp=120,
                diastolic_bp=80, cholesterol=1, glucose=1, smoking=0, alcohol=0, active=1)
    with httpx.Client(base_url="http://127.0.0.1:8001", timeout=120, trust_env=False) as api:
        api.get("/health").raise_for_status()
        api.post("/validate-retina", files=files).raise_for_status()
        result = api.post("/predict", files=files, data=data).raise_for_status().json()
    print({key: result[key] for key in ("image_model", "tabular_model", "combined")})


if __name__ == "__main__":
    main()
