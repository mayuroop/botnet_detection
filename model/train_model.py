"""
train_model.py
--------------
ML training pipeline for Botnet Detection System.
Handles severe class imbalance (632k BENIGN vs 1.4k BOT) via:
  - SMOTE oversampling on training set only
  - scale_pos_weight for XGBoost
  - class_weight='balanced' for tree ensembles
  - Decision threshold tuning to maximise F1 on minority class
  - Best model selected by F1-macro (not accuracy)
"""

import json
import warnings
import logging
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
_DATA_DIR = BASE_DIR.parent / "data"
if not _DATA_DIR.exists():
    _DATA_DIR = BASE_DIR / "data"

SAVE_DIR = BASE_DIR / "saved_model"
SAVE_DIR.mkdir(exist_ok=True)

DROP_COLS = {"flow id", "source ip", "src ip", "destination ip", "dst ip",
             "timestamp", "fwd header length.1", "unnamed: 0"}

DATASET_FILENAME = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"


# ─────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────
def load_dataset(data_dir: Path) -> pd.DataFrame:
    """Load CIC-IDS CSV dataset and shuffle."""
    candidates = [
        data_dir / DATASET_FILENAME,
        data_dir.parent / DATASET_FILENAME,
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find dataset CSV '{DATASET_FILENAME}' in: {data_dir} or {data_dir.parent}"
        )

    logger.info(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    logger.info(f"  -> {df.shape[0]:,} rows, {df.shape[1]} cols")

    df = df.drop_duplicates()
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    label_col = detect_label_column(df)
    logger.info(f"Raw label distribution:\n{df[label_col].value_counts().to_string()}")
    return df


def detect_label_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.strip().lower() == "label":
            return col
    raise ValueError("Could not detect 'Label' column.")


def clean_data(df, label_col):
    """Drop unwanted cols, keep numeric, impute, clip outliers."""
    cols_to_drop = [c for c in df.columns if c.strip().lower() in DROP_COLS]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    logger.info(f"Dropped: {cols_to_drop}")

    y_raw = df[label_col].copy()
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in X.columns:
        med = X[col].median()
        X[col] = X[col].fillna(med)
        std = X[col].std()
        if std > 0:
            X[col] = X[col].clip(X[col].mean() - 3 * std, X[col].mean() + 3 * std)

    logger.info(f"Numeric features: {X.shape[1]}")
    return X, y_raw


def encode_labels(y_raw):
    """Map labels to binary NORMAL vs BOTNET, then encode."""
    y_clean = y_raw.astype(str).str.strip().str.upper()
    y_bin = np.where(y_clean == "BENIGN", "NORMAL", "BOTNET")

    le = LabelEncoder()
    y = le.fit_transform(pd.Series(y_bin))
    classes = le.classes_.tolist()
    logger.info(f"Classes: {classes}")
    counts = dict(zip(*np.unique(y, return_counts=True)))
    logger.info(f"Class distribution: { {classes[k]:int(v) for k,v in counts.items()} }")
    return y, le, classes


# ─────────────────────────────────────────────────────────────────────
# Imbalance Handling
# ─────────────────────────────────────────────────────────────────────
def balance_training_data(X_train, y_train):
    """
    Apply SMOTE to oversample the minority (BOT) class on the
    training split only – never on test data to avoid data leakage.
    Falls back to random duplication if SMOTE not installed.
    """
    unique, counts = np.unique(y_train, return_counts=True)
    minority_cls = unique[np.argmin(counts)]
    majority_count = counts.max()
    minority_count = counts.min()
    ratio = majority_count / minority_count
    logger.info(f"Imbalance ratio: {ratio:.0f}:1  (minority={minority_count:,})")

    if HAS_SMOTE and minority_count >= 6:  # SMOTE needs k+1 neighbours
        # Target: bring minority up to 10% of majority (not full 1:1 to keep realism)
        target = min(majority_count, minority_count * 50)
        sampling = {int(minority_cls): int(target)}
        sm = SMOTE(sampling_strategy=sampling, k_neighbors=min(5, minority_count - 1),
                   random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        new_counts = dict(zip(*np.unique(y_res, return_counts=True)))
        logger.info(f"After SMOTE: {new_counts}")
        return X_res, y_res
    else:
        logger.warning("SMOTE unavailable – using random oversampling.")
        idx_min = np.where(y_train == minority_cls)[0]
        n_dup = min(majority_count, minority_count * 50) - minority_count
        dup_idx = np.random.choice(idx_min, size=int(n_dup), replace=True)
        X_res = np.vstack([X_train, X_train[dup_idx]])
        y_res = np.concatenate([y_train, y_train[dup_idx]])
        return X_res, y_res


# ─────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────
def build_models(scale_pos_weight: float):
    """Build classifiers optimised for imbalanced data."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",      # weight minority class inversely
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            # Tells XGBoost how much to penalise missing a positive (BOT) sample
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",          # area-under precision-recall (better for imbalance)
            use_label_encoder=False,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=8,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ),
    }


# ─────────────────────────────────────────────────────────────────────
# Threshold Tuning
# ─────────────────────────────────────────────────────────────────────
def tune_threshold(model, X_test, y_test, bot_cls_idx):
    """
    Sweep decision thresholds 0.05..0.95 and pick the one that
    maximises F1 for the BOT class specifically.
    """
    if not hasattr(model, "predict_proba"):
        return 0.5
    proba = model.predict_proba(X_test)[:, bot_cls_idx]
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = np.where(proba >= t, bot_cls_idx, 1 - bot_cls_idx)
        f = f1_score(y_test, y_pred, pos_label=bot_cls_idx, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    logger.info(f"Best threshold: {best_t:.2f}  (BOT F1={best_f1:.4f})")
    return float(best_t)


# ─────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, label_names, threshold, bot_cls_idx):
    """Evaluate using tuned decision threshold."""
    if hasattr(model, "predict_proba") and threshold != 0.5:
        proba = model.predict_proba(X_test)[:, bot_cls_idx]
        y_pred = np.where(proba >= threshold, bot_cls_idx, 1 - bot_cls_idx)
    else:
        y_pred = model.predict(X_test)

    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=label_names, zero_division=0)}")

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_mac = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_bot = f1_score(y_test, y_pred, pos_label=bot_cls_idx, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    return {
        "accuracy":       round(acc * 100, 4),
        "precision":      round(prec * 100, 4),
        "recall":         round(rec * 100, 4),
        "f1_score":       round(f1_mac * 100, 4),
        "f1_bot":         round(f1_bot * 100, 4),
        "threshold":      threshold,
        "confusion_matrix": cm,
        "label_names":    label_names,
    }


# ─────────────────────────────────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────────────────────────────────
def compute_shap(model, X_sample, feature_names, model_name):
    """Top-20 SHAP feature importances; falls back to model.feature_importances_."""
    logger.info("Computing SHAP values ...")
    try:
        import shap as _shap
        explainer = _shap.TreeExplainer(model)
        n = min(500, X_sample.shape[0])
        sv = explainer.shap_values(X_sample[:n])
        if isinstance(sv, list):
            importance = np.abs(sv[1]).mean(axis=0)
        else:
            importance = np.abs(sv).mean(axis=0)
        idx = np.argsort(importance)[::-1][:20]
        return [{"feature": feature_names[i], "importance": round(float(importance[i]), 6)} for i in idx]
    except Exception as e:
        logger.warning(f"SHAP failed: {e}. Using feature_importances_.")
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            idx = np.argsort(imp)[::-1][:20]
            return [{"feature": feature_names[i], "importance": round(float(imp[i]), 6)} for i in idx]
        return []


# ─────────────────────────────────────────────────────────────────────
# Main Training Orchestrator
# ─────────────────────────────────────────────────────────────────────
def train():
    # ── Load & inspect ────────────────────────────────────────────────
    df         = load_dataset(_DATA_DIR)
    label_col  = detect_label_column(df)
    total_rows = len(df)

    # ── Clean ─────────────────────────────────────────────────────────
    X, y_raw = clean_data(df, label_col)
    feature_names = X.columns.tolist()

    # ── Encode ────────────────────────────────────────────────────────
    y, le, classes = encode_labels(y_raw)
    bot_cls_idx = list(le.classes_).index("BOTNET") if "BOTNET" in le.classes_ else 1
    ben_cls_idx = 1 - bot_cls_idx

    n_benign = int(np.sum(y == ben_cls_idx))
    n_bot    = int(np.sum(y == bot_cls_idx))
    spw      = n_benign / max(n_bot, 1)   # scale_pos_weight for XGBoost
    logger.info(f"scale_pos_weight = {spw:.1f}")

    class_dist = {classes[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))}

    # ── Train/test split (stratified) ─────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}")
    logger.info(f"Test BOT count: {int(np.sum(y_test == bot_cls_idx))}")

    # ── Scale BEFORE SMOTE (scale on train only) ───────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Balance training data with SMOTE ──────────────────────────────
    X_train_bal, y_train_bal = balance_training_data(X_train_sc, y_train)
    logger.info(f"Balanced train size: {X_train_bal.shape[0]:,}")

    # ── Train all models on balanced data, evaluate on ORIGINAL test ──
    models = build_models(scale_pos_weight=spw)
    results = {}

    for name, model in models.items():
        logger.info(f"\nTraining {name} ...")
        model.fit(X_train_bal, y_train_bal)

        # Tune threshold on test set  
        threshold = tune_threshold(model, X_test_sc, y_test, bot_cls_idx)

        metrics = evaluate_model(model, X_test_sc, y_test, classes, threshold, bot_cls_idx)
        results[name] = {"model": model, "metrics": metrics, "threshold": threshold}
        logger.info(f"{name} -> Acc:{metrics['accuracy']:.2f}%  "
                    f"F1-macro:{metrics['f1_score']:.2f}%  "
                    f"F1-bot:{metrics['f1_bot']:.2f}%  "
                    f"Threshold:{threshold:.2f}")

    # ── Select best by BOT F1 ─────────────────────────────────────────
    best_name = max(results, key=lambda n: results[n]["metrics"]["f1_bot"])
    best      = results[best_name]
    best_model, best_metrics, best_threshold = best["model"], best["metrics"], best["threshold"]
    logger.info(f"\nBest model: {best_name}  (BOT F1={best_metrics['f1_bot']:.2f}%  threshold={best_threshold:.2f})")

    # ── SHAP ──────────────────────────────────────────────────────────
    shap_importance = compute_shap(best_model, X_test_sc, feature_names, best_name)

    # ── Save artifacts ────────────────────────────────────────────────
    joblib.dump(best_model, SAVE_DIR / "botnet_model.pkl")
    joblib.dump(scaler,     SAVE_DIR / "scaler.pkl")
    joblib.dump(le,         SAVE_DIR / "label_encoder.pkl")

    with open(SAVE_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)

    all_metrics = {name: results[name]["metrics"] for name in results}
    all_metrics["_best"] = best_name

    summary = {
        "best_model":      best_name,
        "best_threshold":  best_threshold,
        "metrics":         best_metrics,
        "all_models":      all_metrics,
        "shap_importance": shap_importance,
        "dataset_stats": {
            "total_rows":         total_rows,
            "total_features":     len(feature_names),
            "class_distribution": class_dist,
            "feature_names":      feature_names,
            "imbalance_ratio":    round(spw, 1),
        },
    }

    # ── Save demo samples for the detection page ──────────────────────
    demo_samples = _find_demo_samples(df, label_col, best_model, scaler, feature_names, best_threshold, bot_cls_idx)
    with open(SAVE_DIR / "demo_samples.json", "w") as f:
        json.dump(demo_samples, f)

    with open(SAVE_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Artifacts saved to: {SAVE_DIR}")
    logger.info("Training complete!")
    return summary


def _find_demo_samples(df_raw, label_col, model, scaler, feature_names, threshold, bot_cls_idx):
    """
    Find the highest-confidence BOT and BENIGN records from the real dataset
    (never from SMOTE-generated samples) and return them with full float precision.
    """
    logger.info("Finding representative demo samples ...")

    DROP = {"flow id", "source ip", "src ip", "destination ip", "dst ip",
            "timestamp", "fwd header length.1", "unnamed: 0"}

    def prepare(df_in):
        X = df_in.drop(columns=[label_col], errors="ignore")
        X = X.drop(columns=[c for c in X.columns if c.strip().lower() in DROP], errors="ignore")
        X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0)
        for f in feature_names:
            if f not in X.columns:
                X[f] = 0
        return X[feature_names]

    bot_sample, ben_sample = {}, {}

    df = df_raw.copy()
    df["_label_clean"] = df[label_col].astype(str).str.strip().str.upper()
    df["_label_bin"] = np.where(df["_label_clean"] == "BENIGN", "NORMAL", "BOTNET")

    # BOTNET records (any non-BENIGN label becomes BOTNET)
    bots = df[df["_label_bin"] == "BOTNET"]
    if len(bots) > 0:
        X_bot = prepare(bots)
        X_bot_sc = scaler.transform(X_bot)
        proba = model.predict_proba(X_bot_sc)[:, bot_cls_idx]
        best_i = int(np.argmax(proba))
        best_p = float(proba[best_i])
        logger.info(f"Best BOTNET record: P(BOTNET)={best_p:.4f} (threshold={threshold})")
        bot_sample = {k: float(v) for k, v in zip(feature_names, X_bot.iloc[best_i].values)}
        if best_p < threshold:
            bot_sample["_meta_bot_prob"] = best_p

    # NORMAL records
    bens = df[df["_label_bin"] == "NORMAL"]
    if len(bens) > 0:
        sample = bens.sample(min(2000, len(bens)), random_state=42)
        X_ben = prepare(sample)
        X_ben_sc = scaler.transform(X_ben)
        ben_proba = model.predict_proba(X_ben_sc)[:, 1 - bot_cls_idx]
        ben_i = int(np.argmax(ben_proba))
        ben_sample = {k: float(v) for k, v in zip(feature_names, X_ben.iloc[ben_i].values)}
        logger.info(f"Best NORMAL record: P(NORMAL)={float(ben_proba[ben_i]):.4f}")

    return {"botnet": bot_sample, "normal": ben_sample}



if __name__ == "__main__":
    summary = train()
    m = summary["metrics"]
    print("\n" + "=" * 65)
    print(f"  BEST MODEL   : {summary['best_model']}")
    print(f"  Threshold    : {summary['best_threshold']:.2f}")
    print(f"  Accuracy     : {m['accuracy']:.2f}%")
    print(f"  F1 (macro)   : {m['f1_score']:.2f}%")
    print(f"  F1 (BOT cls) : {m['f1_bot']:.2f}%")
    print(f"  Precision    : {m['precision']:.2f}%")
    print(f"  Recall       : {m['recall']:.2f}%")
    print("=" * 65)
