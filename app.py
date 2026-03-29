"""
app.py
------
Flask entry point for the Botnet Detection Web Application.

Routes:
  GET  /               → Home page (dataset overview + model summary)
  GET  /dashboard      → Analytics dashboard
  GET  /detection      → Detection page

API Endpoints:
  POST /api/predict            → Run botnet prediction
  GET  /api/stats              → Dataset & model statistics
  GET  /api/feature-importance → SHAP top-20 importance
  GET  /api/confusion-matrix   → Confusion matrix data
  POST /api/train              → Trigger model re-training
"""

import json
import logging
import os
import time
import random
import sys
from pathlib import Path

from flask import Flask, render_template, request, jsonify, Response, stream_with_context

# ── Add model/ to sys.path so predictor imports cleanly ──────────────────────
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "model"))

import predictor  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
SAVE_DIR = BASE_DIR / "saved_model"

# ─── Helper: load metrics JSON ───────────────────────────────────────────────

def _load_metrics() -> dict:
    """Load saved training metrics or return empty shell."""
    metrics_path = SAVE_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
#  Page Routes
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Home page."""
    metrics = _load_metrics()
    model_ready = predictor.is_model_ready()
    return render_template("index.html", metrics=metrics, model_ready=model_ready)


@app.route("/dashboard")
def dashboard():
    """Analytics dashboard."""
    metrics = _load_metrics()
    model_ready = predictor.is_model_ready()
    return render_template("dashboard.html", metrics=metrics, model_ready=model_ready)


@app.route("/detection")
def detection():
    """Detection / prediction page."""
    model_ready = predictor.is_model_ready()
    feature_names = predictor.get_feature_names() if model_ready else []
    return render_template("detection.html",
                           feature_names=feature_names,
                           model_ready=model_ready)


@app.route("/live")
def live():
    """Live monitoring page."""
    model_ready = predictor.is_model_ready()
    feature_names = predictor.get_feature_names() if model_ready else []
    return render_template("live_monitor.html",
                           feature_names=feature_names,
                           model_ready=model_ready)


# ═══════════════════════════════════════════════════════════════════════════════
#  API Routes
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    POST /api/predict
    Body: JSON dict of feature_name → numeric_value
    Returns: prediction result with confidence.
    """
    if not predictor.is_model_ready():
        return jsonify({"error": "Model not trained yet. Please train the model first."}), 503

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    try:
        result = predictor.predict(data)
        logger.info(f"Prediction: {result['raw_label']}  confidence={result['confidence']:.1f}%")
        return jsonify(result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats")
def api_stats():
    """GET /api/stats – dataset and model statistics."""
    metrics = _load_metrics()
    if not metrics:
        return jsonify({"error": "Model not trained yet."}), 503
    return jsonify(metrics)


@app.route("/api/feature-importance")
def api_feature_importance():
    """GET /api/feature-importance – SHAP top-20 features."""
    metrics = _load_metrics()
    if not metrics:
        return jsonify({"error": "Model not trained yet."}), 503
    return jsonify(metrics.get("shap_importance", []))


@app.route("/api/confusion-matrix")
def api_confusion_matrix():
    """GET /api/confusion-matrix – confusion matrix + label names."""
    metrics = _load_metrics()
    if not metrics:
        return jsonify({"error": "Model not trained yet."}), 503
    best = metrics.get("metrics", {})
    return jsonify({
        "matrix": best.get("confusion_matrix", []),
        "labels": best.get("label_names", []),
    })


@app.route("/api/samples")
def api_samples():
    """
    GET /api/samples
    Returns highest-confidence BOT and BENIGN records saved during training
    with full float64 precision so they correctly trigger the model threshold.
    """
    samples_path = SAVE_DIR / "demo_samples.json"
    if not samples_path.exists():
        return jsonify({"error": "No demo samples found. Please retrain the model."}), 404
    with open(samples_path) as f:
        samples = json.load(f)
    # Strip internal metadata keys added during training
    for key in list(samples.get("botnet", {}).keys()):
        if str(key).startswith("_meta_"):
            samples["botnet"].pop(key, None)
    return jsonify(samples)


def _load_demo_samples() -> dict:
    samples_path = SAVE_DIR / "demo_samples.json"
    if not samples_path.exists():
        return {}
    with open(samples_path) as f:
        samples = json.load(f)
    for key in list(samples.get("botnet", {}).keys()):
        if str(key).startswith("_meta_"):
            samples["botnet"].pop(key, None)
    return samples


def _jitter_sample(sample: dict, feature_names: list, strength: float) -> dict:
    out = {}
    for f in feature_names:
        try:
            v = float(sample.get(f, 0.0))
        except Exception:
            v = 0.0

        if v == 0.0:
            scale = 1.0
        else:
            scale = abs(v) * strength

        noise = random.gauss(0.0, scale)
        out[f] = float(v + noise)
    return out


@app.route("/api/live-stream")
def api_live_stream():
    """SSE stream of synthetic flows + model predictions."""
    if not predictor.is_model_ready():
        return jsonify({"error": "Model not trained yet. Please train the model first."}), 503

    feature_names = predictor.get_feature_names()
    samples = _load_demo_samples()
    if not samples.get("normal") or not samples.get("botnet"):
        return jsonify({"error": "No demo samples found. Please retrain the model."}), 404

    def gen():
        seq = 0
        while True:
            seq += 1
            is_bot = random.random() < 0.35
            base = samples["botnet"] if is_bot else samples["normal"]
            strength = 0.015 if not is_bot else 0.02
            payload = _jitter_sample(base, feature_names, strength=strength)
            pred = predictor.predict(payload)

            event = {
                "ts": time.time(),
                "seq": seq,
                "input": payload,
                "prediction": pred,
            }

            yield f"data: {json.dumps(event)}\n\n"
            time.sleep(0.6)

    return Response(stream_with_context(gen()), mimetype="text/event-stream")



@app.route("/api/train", methods=["POST"])
def api_train():
    """POST /api/train – trigger model re-training (blocking)."""
    try:
        from model.train_model import train  # noqa
        summary = train()
        return jsonify({
            "status":     "success",
            "best_model": summary["best_model"],
            "metrics":    summary["metrics"],
        })
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
#  Run
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info("Starting Botnet Detection Server …")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
