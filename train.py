"""Reproducible training & honest held-out evaluation for Green Banking (300 branches).

Fixes the scikit-learn 1.7.2 -> 1.10.0 pickle crash (TypeError on DecisionTreeRegressor)
by saving fresh version-matched surrogates under models/, alongside real held-out metrics.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "bank_efficiency_data.csv"
MODELS_DIR = ROOT / "models"

FEATURE_COLS = [
    "x1_OpCost",
    "x2_Staff",
    "z1_GreenDeposits",
    "z2_ESGAccounts",
    "y1_GreenRevenue",
    "y2_CarbonNPL",
]
TARGET_EFF = "E0_NonOriented"
TARGET_CLS = "True_Archetype"

# Friendly labels for the synthetic pattern groups (NOT frontier status!).
ARCHETYPE_MAP = {
    "Archetype_A": "Efficient-Profile Group (Synthetic)",
    "Archetype_B": "Stage 1 Bottleneck",
    "Archetype_C": "Stage 2 Bottleneck",
}


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _make_mlp() -> Pipeline:
    """Scale INSIDE Pipeline so test statistics never leak into training."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1500, random_state=42)),
        ]
    )


def train_and_evaluate(data_path: Path = DATA_PATH, models_dir: Path = MODELS_DIR) -> dict:
    df = pd.read_csv(data_path)
    df[TARGET_CLS] = df[TARGET_CLS].replace(ARCHETYPE_MAP)

    X = df[FEATURE_COLS]
    y_reg = df[TARGET_EFF].to_numpy(dtype=float)
    y_cls = df[TARGET_CLS].to_numpy()

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X, y_reg, y_cls, test_size=0.20, random_state=42, stratify=y_cls
    )

    dummy_reg = DummyRegressor(strategy="mean").fit(X_tr, yr_tr)
    rf_reg = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_tr, yr_tr)
    mlp_reg = _make_mlp().fit(X_tr, yr_tr)

    reg_results = [
        {"model": "mean_baseline", **_reg_metrics(yr_te, dummy_reg.predict(X_te))},
        {"model": "random_forest", **_reg_metrics(yr_te, np.clip(rf_reg.predict(X_te), 0.0, 1.0))},
        {"model": "mlp_sklearn", **_reg_metrics(yr_te, np.clip(mlp_reg.predict(X_te), 0.0, 1.0))},
    ]

    dummy_cls = DummyClassifier(strategy="most_frequent").fit(X_tr, yc_tr)
    rf_cls = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, yc_tr)
    cls_results = [
        {
            "model": "most_frequent_baseline",
            "accuracy": round(float(accuracy_score(yc_te, dummy_cls.predict(X_te))), 4),
            "macro_f1": round(float(f1_score(yc_te, dummy_cls.predict(X_te), average="macro", zero_division=0)), 4),
        },
        {
            "model": "random_forest",
            "accuracy": round(float(accuracy_score(yc_te, rf_cls.predict(X_te))), 4),
            "macro_f1": round(float(f1_score(yc_te, rf_cls.predict(X_te), average="macro", zero_division=0)), 4),
        },
    ]

    rf_reg_full = RandomForestRegressor(n_estimators=200, random_state=42).fit(X, y_reg)
    mlp_reg_full = _make_mlp().fit(X, y_reg)
    rf_cls_full = RandomForestClassifier(n_estimators=200, random_state=42).fit(X, y_cls)

    reg_imp = {f: round(float(w), 4) for f, w in zip(FEATURE_COLS, rf_reg_full.feature_importances_)}
    cls_imp = {f: round(float(w), 4) for f, w in zip(FEATURE_COLS, rf_cls_full.feature_importances_)}

    slack_cols = ["Slack_OpCost", "Slack_Staff", "Slack_Revenue", "Slack_CarbonNPL"]
    all_slacks_zero = (df[slack_cols].abs() <= 1e-6).all(axis=1)
    frontier_count = int(((df[TARGET_EFF] >= 0.99) | all_slacks_zero).sum())

    metrics = {
        "n_rows": int(len(df)),
        "train_n": int(len(X_tr)),
        "test_n": int(len(X_te)),
        "frontier_count_non_oriented": frontier_count,
        "e0_non_oriented_min": round(float(df[TARGET_EFF].min()), 4),
        "e0_non_oriented_max": round(float(df[TARGET_EFF].max()), 4),
        "e0_non_oriented_mean": round(float(df[TARGET_EFF].mean()), 4),
        "regression_test": reg_results,
        "classification_test": cls_results,
        "regressor_feature_importance": reg_imp,
        "classifier_feature_importance": cls_imp,
        "note": "Synthetic 300-branch dataset; 80/20 stratified hold-out split (n=60 test rows).",
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"rf_reg": rf_reg_full, "mlp_reg": mlp_reg_full, "rf_cls": rf_cls_full, "features": FEATURE_COLS},
        models_dir / "surrogates.joblib",
    )
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))
