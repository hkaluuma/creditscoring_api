# Scoring API

Lightweight FastAPI service that exposes feature transformation and prediction endpoints. The service expects a serialized feature encoders object (`feature_encoders.pkl`) and a trained model (`model.pkl`) to be present in the repository root or provided via environment variables.

**Prerequisites**
- **Python:** 3.10 or newer
- **Dependencies:** install from `requirements.txt`

**Quick Start**

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. (Optional) Place your artifacts in the repo root or set env vars:

- `FEATURE_ENCODERS_PATH` — path to `feature_encoders.pkl`
- `MODEL_PATH` — path to `model.pkl`

If both env vars are unset the app will look for `feature_encoders.pkl` and `model.pkl` in the repository root.

3. Run the API (development):

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Endpoints**

- `GET /health` — returns `{ "ok": true }` when encoders are loaded.
- `GET /info` — returns a summary of the loaded encoders and model status.
- `POST /transform` — apply feature encoders to input records. Request body:

```json
{ "records": [{"col1": "value", "col2": 123}, {"col1": "x", "col2": 456}] }
```

Response: `{ "transformed": [...] }` (list of transformed records or arrays).

- `POST /predict` — transforms records and returns model predictions. Request body:

```json
{
  "records": [{"col1": "value", "col2": 123}],
  "class_mapping": {"0":"bad","1":"fair","2":"good"}
}
```

Response: `{"predictions": [{"label": "fair", "raw": 1, "probabilities": [0.1,0.8,0.1]}]}`

Notes:
- The API attempts to detect whether `feature_encoders.pkl` contains a scikit-learn transformer (with `.transform()`) or a dictionary mapping column names to per-column encoders.
- The model is expected to implement `predict()` and optionally `predict_proba()`; the endpoint will include probabilities when available.

**Troubleshooting**
- If the service fails to start with messages about missing files, ensure `feature_encoders.pkl` and `model.pkl` exist or set `FEATURE_ENCODERS_PATH` / `MODEL_PATH`.
- Check `/info` to see loader errors returned by the app.

**Examples (curl)**

Transform example:

```bash
curl -s -X POST "http://localhost:8000/transform" -H "Content-Type: application/json" \
  -d '{"records":[{"feature_a":"x","feature_b":5}]}'
```

Predict example:

```bash
curl -s -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
  -d '{"records":[{"feature_a":"x","feature_b":5}], "class_mapping": {"0":"neg","1":"pos"}}'
```

**Where to look in the repo**
- App entrypoint: [api/main.py](api/main.py)
- Dependencies: [requirements.txt](requirements.txt)

If you want, I can also add example Python snippets or a minimal test harness next.
