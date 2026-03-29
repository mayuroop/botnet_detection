"""
predictor.py
------------
Inference wrapper for Botnet Detection model.
Loads model + threshold from saved artifacts; uses threshold-adjusted
predict_proba() so the model actually fires on botnet traffic.
"""

import json
import logging
import numpy as np
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
SAVE_DIR = BASE_DIR / "saved_model"

# Singleton cache
_model         = None
_scaler        = None
_le            = None
_feature_names = None
_threshold     = 0.5   # overwritten from metrics.json on load
_bot_cls_idx   = 1     # index of BOT class in predict_proba output


def _load_artifacts():
    global _model, _scaler, _le, _feature_names, _threshold, _bot_cls_idx

    if _model is not None:
        return

    logger.info("Loading model artifacts ...")
    _model  = joblib.load(SAVE_DIR / "botnet_model.pkl")
    _scaler = joblib.load(SAVE_DIR / "scaler.pkl")
    _le     = joblib.load(SAVE_DIR / "label_encoder.pkl")

    with open(SAVE_DIR / "feature_names.json") as f:
        _feature_names = json.load(f)

    # Load the tuned decision threshold from metrics.json
    metrics_path = SAVE_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            m = json.load(f)
        _threshold = float(m.get("best_threshold", 0.5))
        logger.info(f"Loaded decision threshold: {_threshold:.2f}")

    # Determine which class index corresponds to BOT
    classes = list(_le.classes_)
    _bot_cls_idx = classes.index("BOTNET") if "BOTNET" in classes else 1

    logger.info(f"Model loaded. Features: {len(_feature_names)}, BOT idx: {_bot_cls_idx}")


def get_feature_names() -> list:
    _load_artifacts()
    return _feature_names


def predict(input_dict: dict) -> dict:
    """
    Classify a flow using the tuned decision threshold.
    Returns label, is_botnet, confidence, probabilities.
    """
    _load_artifacts()

    # Build aligned feature vector
    row = np.array([float(input_dict.get(f, 0.0)) for f in _feature_names]).reshape(1, -1)
    row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    row_scaled = _scaler.transform(row)

    probas = {}
    confidence = 100.0
    is_botnet = False

    if hasattr(_model, "predict_proba"):
        proba = _model.predict_proba(row_scaled)[0]
        classes = list(_le.classes_)

        # Apply tuned threshold: if P(BOTNET) >= threshold -> BOTNET
        bot_prob = float(proba[_bot_cls_idx])
        is_botnet = bot_prob >= _threshold

        pred_label = "BOTNET" if is_botnet else classes[1 - _bot_cls_idx]
        confidence = round(bot_prob * 100 if is_botnet else (1 - bot_prob) * 100, 2)

        for idx, cls in enumerate(classes):
            probas[cls] = round(float(proba[idx]) * 100, 2)
    else:
        pred_class = int(_model.predict(row_scaled)[0])
        pred_label = _le.inverse_transform([pred_class])[0]
        is_botnet = pred_label.strip().upper() == "BOTNET"

    return {
        "label":         pred_label,
        "raw_label":     pred_label,
        "is_botnet":     is_botnet,
        "confidence":    confidence,
        "probabilities": probas,
        "threshold_used": _threshold,
    }


def is_model_ready() -> bool:
    required = ["botnet_model.pkl", "scaler.pkl", "label_encoder.pkl", "feature_names.json"]
    return all((SAVE_DIR / f).exists() for f in required)
