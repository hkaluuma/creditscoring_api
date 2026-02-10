from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import os
import traceback
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from contextlib import asynccontextmanager




class TransformRequest(BaseModel):
    records: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None


class PredictRequest(TransformRequest):
    # optional override for class mapping, e.g. {"0":"bad","1":"fair","2":"good"}
    class_mapping: Optional[Dict[str, str]] = None


def load_encoders(path: Optional[str] = None):
    # Resolve default path: repository root / feature_encoders.pkl
    if path is None:
        repo_root = Path(__file__).resolve().parents[1]
        path = os.environ.get("FEATURE_ENCODERS_PATH") or str(repo_root / "feature_encoders.pkl")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"feature encoders file not found at {p}")
    return joblib.load(p)


def load_model(path: Optional[str] = None):
    if path is None:
        repo_root = Path(__file__).resolve().parents[1]
        path = os.environ.get("MODEL_PATH") or str(repo_root / "model.pkl")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"model file not found at {p}")
    return joblib.load(p)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.encoders = load_encoders()
    except Exception:
        app.state.encoders = None
        app.state.load_error = traceback.format_exc()

    try:
        app.state.model = load_model()
        app.state.model_loaded = True
    except Exception:
        app.state.model = None
        app.state.model_loaded = False
        app.state.model_load_error = traceback.format_exc()

    yield


# Create the FastAPI app using the lifespan handler
app = FastAPI(title="Feature Encoders API", lifespan=lifespan)


@app.get("/health")
def health():
    ok = app.state.encoders is not None
    return {"ok": ok}


@app.get("/info")
def info():
    if app.state.encoders is None:
        return {"loaded": False, "error": getattr(app.state, "load_error", None)}

    enc = app.state.encoders
    try:
        # Attempt to summarize encoder object
        if isinstance(enc, dict):
            keys = list(enc.keys())
            types = {k: type(v).__name__ for k, v in enc.items()}
            return {"loaded": True, "type": "dict", "keys": keys, "types": types}
        else:
            info = {"loaded": True, "type": type(enc).__name__}
            info["model_loaded"] = getattr(app.state, "model_loaded", False)
            if not info["model_loaded"]:
                info["model_error"] = getattr(app.state, "model_load_error", None)
            else:
                info["model_type"] = type(getattr(app.state, "model")).__name__
            return info
    except Exception:
        return {"loaded": True, "type": type(enc).__name__}


def _to_dataframe(records: Union[List[Dict[str, Any]], Dict[str, Any]]) -> pd.DataFrame:
    if isinstance(records, dict):
        # single record
        return pd.DataFrame([records])
    return pd.DataFrame(records)


def _apply_encoders(df: pd.DataFrame, enc) -> np.ndarray:
    # Attempt to transform the dataframe using the same logic as /transform
    if hasattr(enc, "transform"):
        transformed = enc.transform(df)
        if isinstance(transformed, pd.DataFrame):
            return transformed.values
        return np.asarray(transformed)

    if isinstance(enc, dict):
        out_df = pd.DataFrame()
        for col in df.columns:
            if col in enc:
                encoder = enc[col]
                try:
                    transformed_col = encoder.transform(df[[col]])
                except Exception:
                    transformed_col = encoder.transform(df[col])

                try:
                    t = pd.DataFrame(transformed_col)
                    t.columns = [f"{col}_{i}" for i in range(t.shape[1])]
                    out_df = pd.concat([out_df, t.reset_index(drop=True)], axis=1)
                except Exception:
                    out_df[col] = transformed_col
            else:
                out_df[col] = df[col]

        return out_df.values

    raise RuntimeError("Unsupported encoder object type for prediction")


@app.post("/transform")
def transform(req: TransformRequest):
    if app.state.encoders is None:
        raise HTTPException(status_code=500, detail={"error": "encoders not loaded", "trace": getattr(app.state, "load_error", None)})

    if not req.records:
        raise HTTPException(status_code=400, detail="no records provided")

    df = _to_dataframe(req.records)
    enc = app.state.encoders

    # If encoders is a scikit-learn transformer with a transform method that accepts DataFrame
    try:
        if hasattr(enc, "transform"):
            transformed = enc.transform(df)
            # try to return array as list, or DataFrame if we can build one
            try:
                cols = None
                # some transformers (ColumnTransformer) expose get_feature_names_out
                if hasattr(enc, "get_feature_names_out"):
                    cols = list(enc.get_feature_names_out())
                if cols is not None:
                    out = pd.DataFrame(transformed, columns=cols)
                    return {"transformed": out.to_dict(orient="records")}
            except Exception:
                pass

            # fallback: return as list of lists
            if hasattr(transformed, "tolist"):
                return {"transformed": transformed.tolist()}
            return {"transformed": list(transformed)}

        # If encoders is a dict mapping column -> encoder
        if isinstance(enc, dict):
            out_df = pd.DataFrame()
            for col in df.columns:
                if col in enc:
                    encoder = enc[col]
                    try:
                        transformed_col = encoder.transform(df[[col]])
                    except Exception:
                        # try transforming the single column values
                        transformed_col = encoder.transform(df[col])

                    # transformed_col may be 2D (e.g., OneHotEncoder)
                    try:
                        t = pd.DataFrame(transformed_col)
                        # name columns to include original col as prefix
                        t.columns = [f"{col}_{i}" for i in range(t.shape[1])]
                        out_df = pd.concat([out_df, t.reset_index(drop=True)], axis=1)
                    except Exception:
                        out_df[col] = transformed_col
                else:
                    # passthrough
                    out_df[col] = df[col]

            return {"transformed": out_df.to_dict(orient="records")}

        raise HTTPException(status_code=500, detail="unsupported encoder object type")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": str(e)})


@app.post("/predict")
def predict(req: PredictRequest):
    if app.state.encoders is None:
        raise HTTPException(status_code=500, detail={"error": "encoders not loaded", "trace": getattr(app.state, "load_error", None)})

    if not getattr(app.state, "model_loaded", False) or app.state.model is None:
        raise HTTPException(status_code=500, detail={"error": "model not loaded", "trace": getattr(app.state, "model_load_error", None)})

    if not req.records:
        raise HTTPException(status_code=400, detail="no records provided")

    df = _to_dataframe(req.records)
    try:
        X = _apply_encoders(df, app.state.encoders)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "failed to apply encoders", "detail": str(e)})

    model = app.state.model
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
        else:
            probs = None

        preds = model.predict(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": "model prediction failed", "detail": str(e)})

    # Determine mapping from model classes or fallback
    class_map = {0: "bad", 1: "fair", 2: "good"}
    try:
        if hasattr(model, "classes_"):
            classes = list(model.classes_)
            # if classes are strings like 'good','bad', use them as-is
            if all(isinstance(c, str) for c in classes):
                # map to themselves
                class_map = {i: c for i, c in enumerate(classes)}
            else:
                # numeric classes: map using default ordering if lengths match
                if len(classes) == len(class_map):
                    class_map = {int(classes[i]): class_map[i] for i in range(len(classes))}
    except Exception:
        pass

    # allow override from request
    if req.class_mapping:
        try:
            # keys from JSON are strings; convert to ints if possible
            class_map = {int(k): v for k, v in req.class_mapping.items()}
        except Exception:
            class_map = {k: v for k, v in req.class_mapping.items()}

    results = []
    for i, p in enumerate(preds):
        label = None
        try:
            label = class_map[int(p)]
        except Exception:
            label = str(p)

        item = {"label": label, "raw": p}
        if probs is not None:
            item["probabilities"] = probs[i].tolist()
        results.append(item)

    return {"predictions": results}
