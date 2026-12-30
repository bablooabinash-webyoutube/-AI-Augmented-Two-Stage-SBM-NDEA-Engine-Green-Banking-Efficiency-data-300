"""Offline data, frontier-logic, model-loading, and metrics tests."""

import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_csv_bounds_and_no_nulls():
    df = pd.read_csv(ROOT / "bank_efficiency_data.csv")
    assert len(df) == 300
    assert df.isna().sum().sum() == 0
    for col in ["E0_NonOriented", "E1_NonOriented", "E2_NonOriented", "E0_Input", "E0_Output"]:
        assert (df[col] >= 0.0).all() and (df[col] <= 1.0001).all()


def test_br001_and_br002_not_marked_frontier():
    """BR_001 (E0=0.5311) and BR_002 (E0=0.4734) must NEVER be labeled frontier branches."""
    df = pd.read_csv(ROOT / "bank_efficiency_data.csv")
    slack_cols = ["Slack_OpCost", "Slack_Staff", "Slack_Revenue", "Slack_CarbonNPL"]
    for bid in ["BR_001", "BR_002"]:
        row = df[df["Branch_ID"] == bid].iloc[0]
        is_frontier = (row["E0_NonOriented"] >= 0.99) or all(abs(row[c]) <= 1e-6 for c in slack_cols)
        assert not is_frontier


def test_saved_surrogates_load_and_predict_cleanly():
    bundle = joblib.load(ROOT / "models" / "surrogates.joblib")
    df = pd.read_csv(ROOT / "bank_efficiency_data.csv")
    sample = df[bundle["features"]].iloc[[0]]
    p_rf = float(bundle["rf_reg"].predict(sample)[0])
    p_mlp = float(bundle["mlp_reg"].predict(sample)[0])
    assert 0.0 <= p_rf <= 1.05
    assert -0.5 <= p_mlp <= 1.5


def test_metrics_json_structure():
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_n"] + metrics["test_n"] == 300
    assert abs(sum(metrics["regressor_feature_importance"].values()) - 1.0) < 1e-2
    assert len(metrics["regression_test"]) == 3
    assert len(metrics["classification_test"]) == 2
