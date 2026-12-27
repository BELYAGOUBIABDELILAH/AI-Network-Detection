# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Unit tests for Layer 2 supervised models, float32/schema enforcement, sample weights, decision rule, and save/load."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import src.data_pipeline as dp
import src.layer2_supervised as l2

PROJ_ROOT = Path(__file__).resolve().parent.parent


def _make_valid_df(n: int = 12) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    arr = rng.uniform(1.0, 1000.0, size=(n, len(dp.FEATURE_ORDER))).astype(np.float32)
    return pd.DataFrame({col: arr[:, i] for i, col in enumerate(dp.FEATURE_ORDER)})


def test_float32_enforcement_and_schema_validation() -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    df32 = _make_valid_df(8)
    out = l2.ensure_float32_features(df32, schema_path=schema_path)
    assert list(out.columns) == list(dp.FEATURE_ORDER)
    assert all(out[c].dtype == np.float32 for c in dp.FEATURE_ORDER)

    arr32 = df32.to_numpy(dtype=np.float32)
    out_arr = l2.ensure_float32_features(arr32, schema_path=schema_path)
    assert list(out_arr.columns) == list(dp.FEATURE_ORDER)
    assert all(out_arr[c].dtype == np.float32 for c in dp.FEATURE_ORDER)

    df64 = df32.astype(np.float64)
    with pytest.raises(ValueError, match="dtype mismatch"):
        l2.ensure_float32_features(df64, schema_path=schema_path)

    with pytest.raises(ValueError, match="dtype mismatch"):
        l2.ensure_float32_features(arr32.astype(np.float64), schema_path=schema_path)

    df_extra = df32.copy()
    df_extra["original_row_count"] = np.float32(1.0)
    with pytest.raises(ValueError, match="columns mismatch"):
        l2.ensure_float32_features(df_extra, schema_path=schema_path)

    swapped_cols = list(dp.FEATURE_ORDER)
    swapped_cols[0], swapped_cols[1] = swapped_cols[1], swapped_cols[0]
    with pytest.raises(ValueError, match="columns mismatch"):
        l2.ensure_float32_features(df32[swapped_cols], schema_path=schema_path)

    df_nan = df32.copy()
    df_nan.iloc[0, 0] = np.float32(np.nan)
    with pytest.raises(ValueError, match="NaN or infinite"):
        l2.ensure_float32_features(df_nan, schema_path=schema_path)


def test_strict_data_isolation_refuses_test_split() -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    with pytest.raises(ValueError, match="Strict data isolation"):
        l2.load_processed_split(
            PROJ_ROOT / "data" / "processed" / "test.csv",
            schema_path=schema_path,
            allow_test=False,
        )


def test_model_schema_mismatch_raises_value_error(tmp_path: Path) -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    df32 = _make_valid_df(18)
    y = np.array([i % 6 for i in range(18)], dtype=np.int64)

    clf = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=42)
    clf.fit(df32, y)

    m1 = tmp_path / "bad_order.joblib"
    l2.save_model_artifact(
        clf,
        m1,
        model_family="random_forest",
        run_id="test_bad_order",
        params={"max_depth": 3},
        schema_path=schema_path,
    )
    meta1_path = m1.with_suffix(".meta.json")
    meta1 = json.loads(meta1_path.read_text(encoding="utf-8"))
    meta1["feature_order"] = list(reversed(meta1["feature_order"]))
    meta1_path.write_text(json.dumps(meta1), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_order mismatch"):
        l2.load_model_artifact(m1, schema_path=schema_path)

    meta1["feature_order"] = list(dp.FEATURE_ORDER)
    meta1["dtype"] = "float64"
    meta1_path.write_text(json.dumps(meta1), encoding="utf-8")
    with pytest.raises(ValueError, match="dtype mismatch"):
        l2.load_model_artifact(m1, schema_path=schema_path)

    df_wrong_names = df32.copy()
    df_wrong_names.columns = [f"wrong_{i}" for i in range(len(dp.FEATURE_ORDER))]
    clf_bad = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=42)
    clf_bad.fit(df_wrong_names, y)
    m2 = tmp_path / "bad_names_in.joblib"
    joblib.dump(clf_bad, m2)
    with pytest.raises(ValueError, match="feature_names_in_ mismatch"):
        l2.load_model_artifact(m2, schema_path=schema_path)


def test_sample_weight_independent_of_original_row_count(tmp_path: Path) -> None:
    df32 = _make_valid_df(12)
    labels = ["BENIGN"] * 8 + ["DOS_DDOS"] * 3 + ["BOTNET"] * 1

    df_a = df32.copy()
    df_a["mapped_label"] = labels
    df_a["original_row_count"] = np.ones(12, dtype=np.int64)

    df_b = df32.copy()
    df_b["mapped_label"] = labels
    df_b["original_row_count"] = np.array([1, 5000, 10000, 1, 1, 1, 1, 1, 99999, 1, 1, 50000], dtype=np.int64)

    csv_a = tmp_path / "train_a.csv"
    csv_b = tmp_path / "train_b.csv"
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    X_a, y_a = l2.load_processed_split(csv_a, schema_path=schema_path)
    X_b, y_b = l2.load_processed_split(csv_b, schema_path=schema_path)

    assert "original_row_count" not in X_a.columns
    assert "original_row_count" not in X_b.columns
    assert np.array_equal(y_a, y_b)

    w_a = l2.compute_balanced_sample_weights(y_a)
    w_b = l2.compute_balanced_sample_weights(y_b)
    assert np.allclose(w_a, w_b)

    for cls_idx in np.unique(y_a):
        assert np.isclose(w_a[y_a == cls_idx].sum(), len(y_a) / len(np.unique(y_a)))


def test_decision_rule_threshold_behavior() -> None:
    proba = np.array(
        [
            [0.80, 0.20, 0.00, 0.00, 0.00, 0.00],
            [0.10, 0.70, 0.20, 0.00, 0.00, 0.00],
            [0.35, 0.05, 0.60, 0.00, 0.00, 0.00],
            [0.35, 0.00, 0.00, 0.65, 0.00, 0.00],
            [0.01, 0.00, 0.00, 0.00, 0.99, 0.00],
        ],
        dtype=np.float64,
    )

    pred_065, probs_065, alert_065 = l2.apply_decision_rule(proba, threshold=0.65)
    assert [l2.CLASSES[i] for i in pred_065] == [
        "BENIGN",
        "DOS_DDOS",
        "BENIGN",
        "BRUTE_FORCE",
        "WEB_ATTACK",
    ]
    assert alert_065.tolist() == [False, True, False, True, True]
    assert np.allclose(probs_065, [0.80, 0.70, 0.60, 0.65, 0.99])

    pred_099, _, alert_099 = l2.apply_decision_rule(proba, threshold=0.99)
    assert [l2.CLASSES[i] for i in pred_099] == [
        "BENIGN",
        "BENIGN",
        "BENIGN",
        "BENIGN",
        "WEB_ATTACK",
    ]
    assert alert_099.tolist() == [False, False, False, False, True]


def test_model_save_load_roundtrip_and_frozen_artifact_on_val() -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    prod_path = PROJ_ROOT / "artifacts" / "models" / "layer2_production.joblib"
    results_path = PROJ_ROOT / "artifacts" / "layer2_validation_results.json"

    assert prod_path.exists(), f"Missing frozen model: {prod_path}"
    assert results_path.exists(), f"Missing validation results: {results_path}"

    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["data_isolation"]["test_touched"] is False
    assert results["frozen"] is True
    assert results["stop_conditions"]["triggered"] is False

    model, meta = l2.load_model_artifact(prod_path, schema_path=schema_path)
    assert meta["feature_order"] == list(dp.FEATURE_ORDER)
    assert meta["dtype"] == "float32"
    assert meta["schema_version"] == 1

    val_df = pd.read_csv(
        PROJ_ROOT / "data" / "processed" / "val.csv",
        usecols=list(dp.FEATURE_ORDER),
        dtype={c: np.float32 for c in dp.FEATURE_ORDER},
        nrows=25,
    )
    preds, probs, alerts = l2.predict_with_threshold(
        model,
        val_df,
        threshold=float(meta["frozen_threshold"]),
        schema_path=schema_path,
    )
    assert len(preds) == 25
    assert all(p in l2.CLASSES for p in preds)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert alerts.dtype == bool
