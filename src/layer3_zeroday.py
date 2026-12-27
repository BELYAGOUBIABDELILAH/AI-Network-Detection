# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Layer 3 IsolationForest anomaly detector trained on 2017 BENIGN flows."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import yaml

from src.data_pipeline import FEATURE_ORDER
from src.layer2_supervised import (
    BENIGN_IDX,
    ensure_float32_features,
    get_package_versions,
    load_and_validate_schema,
    load_processed_split,
)


def compute_medians_and_iqrs(
    X_benign: pd.DataFrame | np.ndarray,
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compute per-feature medians, raw IQRs (Q75 - Q25), and effective IQRs (0 -> 1.0 fallback)."""
    X_df = ensure_float32_features(X_benign, schema_path=schema_path)
    arr = X_df.to_numpy(dtype=np.float64, copy=False)
    if len(arr) == 0:
        raise ValueError("Cannot compute medians and IQRs from empty array.")

    q25 = np.percentile(arr, 25, axis=0)
    q50 = np.percentile(arr, 50, axis=0)
    q75 = np.percentile(arr, 75, axis=0)
    iqr = q75 - q25

    medians: dict[str, float] = {}
    raw_iqrs: dict[str, float] = {}
    eff_iqrs: dict[str, float] = {}
    for idx, feat in enumerate(FEATURE_ORDER):
        m = float(q50[idx])
        r = float(iqr[idx])
        e = r if r > 0.0 else 1.0
        medians[feat] = m
        raw_iqrs[feat] = r
        eff_iqrs[feat] = e
    return medians, raw_iqrs, eff_iqrs


def compute_anomaly_scores(model: IsolationForest, X: pd.DataFrame | np.ndarray, schema_path: str | Path = "artifacts/feature_schema.json") -> np.ndarray:
    """Return anomaly scores = -decision_function(X), so higher means more anomalous."""
    X_df = ensure_float32_features(X, schema_path=schema_path)
    scores = -model.decision_function(X_df)
    return np.asarray(scores, dtype=np.float64)


def compute_anomaly_percentile(score: float, sorted_ref_scores: np.ndarray) -> float:
    """Compute 0-100 percentile of anomaly score against sorted validation BENIGN scores."""
    if len(sorted_ref_scores) == 0:
        return 0.0
    rank = int(np.searchsorted(sorted_ref_scores, np.float32(score), side="right"))
    pct = (rank / float(len(sorted_ref_scores))) * 100.0
    return float(min(100.0, max(0.0, round(pct, 4))))


def top_deviating_features(
    row_values: np.ndarray | pd.Series | dict[str, float],
    medians: dict[str, float],
    effective_iqrs: dict[str, float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top_k features ranked by |value - benign_median| / effective_benign_iqr (0 -> 1 fallback)."""
    if isinstance(row_values, pd.Series):
        vals = [float(row_values[f]) for f in FEATURE_ORDER]
    elif isinstance(row_values, dict):
        vals = [float(row_values[f]) for f in FEATURE_ORDER]
    else:
        arr = np.asarray(row_values, dtype=np.float64).ravel()
        if len(arr) != len(FEATURE_ORDER):
            raise ValueError(f"Expected {len(FEATURE_ORDER)} feature values, got {len(arr)}.")
        vals = [float(v) for v in arr]

    deviations: list[dict[str, Any]] = []
    for idx, feat in enumerate(FEATURE_ORDER):
        val = vals[idx]
        med = float(medians[feat])
        iqr = float(effective_iqrs[feat])
        if iqr <= 0.0:
            iqr = 1.0
        dev = abs(val - med) / iqr
        deviations.append(
            {
                "feature": feat,
                "value": round(val, 6),
                "benign_median": round(med, 6),
                "benign_iqr": round(iqr, 6),
                "deviation": round(float(dev), 6),
            }
        )
    deviations.sort(key=lambda d: (-d["deviation"], FEATURE_ORDER.index(d["feature"])))
    return deviations[:top_k]


def save_layer3_artifact(
    bundle: dict[str, Any],
    model_path: str | Path = "artifacts/models/layer3_zeroday.joblib",
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> dict[str, Any]:
    """Save Layer 3 IsolationForest bundle and companion JSON metadata."""
    schema = load_and_validate_schema(schema_path)
    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    size_bytes = int(out_path.stat().st_size)

    meta = {
        "model_family": "isolation_forest",
        "params": bundle["params"],
        "feature_order": schema["feature_order"],
        "dtype": schema["dtype"],
        "schema_version": schema["version"],
        "threshold_2017": float(bundle["threshold_2017"]),
        "target_fpr": float(bundle["target_fpr"]),
        "actual_val_benign_fpr": float(bundle["actual_val_benign_fpr"]),
        "val_benign_count": int(len(bundle["sorted_val_benign_scores"])),
        "val_benign_medians": bundle["val_benign_medians"],
        "val_benign_raw_iqrs": bundle["val_benign_raw_iqrs"],
        "val_benign_effective_iqrs": bundle["val_benign_effective_iqrs"],
        "train_benign_count": int(bundle["train_benign_count"]),
        "train_time_sec": float(bundle["train_time_sec"]),
        "model_path": str(out_path),
        "model_file_size_bytes": size_bytes,
        "model_file_size_mb": round(size_bytes / (1024 * 1024), 4),
        "package_versions": get_package_versions(),
    }
    meta_path = out_path.with_suffix(".meta.json")
    with meta_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    return meta


def load_layer3_artifact(
    model_path: str | Path = "artifacts/models/layer3_zeroday.joblib",
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load Layer 3 bundle and validate schema strictly against feature_schema.json."""
    schema = load_and_validate_schema(schema_path)
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Layer 3 artifact not found: {m_path}")

    bundle = joblib.load(m_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid Layer 3 bundle at {m_path}.")

    if bundle.get("schema_version") != schema["version"]:
        raise ValueError(
            f"Layer 3 schema_version mismatch: expected {schema['version']!r}, got {bundle.get('schema_version')!r}."
        )
    if list(bundle.get("feature_order", [])) != schema["feature_order"]:
        raise ValueError(
            f"Layer 3 feature_order mismatch: expected {schema['feature_order']!r}, got {bundle.get('feature_order')!r}."
        )
    if bundle.get("dtype") != schema["dtype"]:
        raise ValueError(
            f"Layer 3 dtype mismatch: expected {schema['dtype']!r}, got {bundle.get('dtype')!r}."
        )

    model = bundle["model"]
    if hasattr(model, "feature_names_in_"):
        model_features = [str(c) for c in model.feature_names_in_]
        if model_features != schema["feature_order"]:
            raise ValueError(
                f"Layer 3 model feature_names_in_ mismatch: expected {schema['feature_order']!r}, got {model_features!r}."
            )

    meta_path = m_path.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("feature_order") != schema["feature_order"]:
            raise ValueError("Layer 3 companion meta.json feature_order mismatch.")
        if meta.get("dtype") != schema["dtype"]:
            raise ValueError("Layer 3 companion meta.json dtype mismatch.")
        if meta.get("schema_version") != schema["version"]:
            raise ValueError("Layer 3 companion meta.json schema_version mismatch.")

    return bundle, meta


def resolve_layer3_settings(
    bundle: dict[str, Any],
    config: dict[str, Any] | None = None,
    project_root: str | Path = ".",
) -> tuple[float, dict[str, float], dict[str, float], str]:
    """Resolve active Layer 3 threshold and benign medians/IQRs from config (2017 vs local calibration)."""
    threshold = float(bundle["threshold_2017"])
    medians = dict(bundle["val_benign_medians"])
    iqrs = dict(bundle["val_benign_effective_iqrs"])
    mode_used = "2017"

    if config is None:
        return threshold, medians, iqrs, mode_used

    cal_cfg = config.get("calibration", {})
    req_mode = str(cal_cfg.get("threshold_mode", "2017")).lower()
    if req_mode == "local":
        cal_rel = cal_cfg.get("local_calibration_path", "data/layer3_calibration.json")
        cal_path = Path(cal_rel)
        if not cal_path.is_absolute():
            cal_path = Path(project_root) / cal_path
        if cal_path.exists():
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            threshold = float(cal_data["local_threshold"])
            mode_used = "local"
            if cal_cfg.get("use_local_medians_iqrs", False) and "local_medians" in cal_data and "local_effective_iqrs" in cal_data:
                medians = {k: float(v) for k, v in cal_data["local_medians"].items()}
                iqrs = {k: float(v) for k, v in cal_data["local_effective_iqrs"].items()}
    return threshold, medians, iqrs, mode_used


def train_and_calibrate_layer3(
    project_root: str | Path = ".",
    *,
    n_estimators: int = 100,
    random_state: int = 42,
    target_fpr: float = 0.02,
) -> dict[str, Any]:
    """Train IsolationForest on train BENIGN only, calibrate 2% FPR threshold on val BENIGN only."""
    root = Path(project_root).resolve()
    schema_path = root / "artifacts" / "feature_schema.json"
    schema = load_and_validate_schema(schema_path)

    X_train, y_train = load_processed_split(
        root / "data" / "processed" / "train.csv",
        schema_path=schema_path,
        allow_test=False,
    )
    X_val, y_val = load_processed_split(
        root / "data" / "processed" / "val.csv",
        schema_path=schema_path,
        allow_test=False,
    )

    X_train_ben = X_train.loc[y_train == BENIGN_IDX].reset_index(drop=True)
    X_val_ben = X_val.loc[y_val == BENIGN_IDX].reset_index(drop=True)

    params = {
        "n_estimators": int(n_estimators),
        "random_state": int(random_state),
        "n_jobs": -1,
    }
    t0 = time.perf_counter()
    iso = IsolationForest(**params)
    iso.fit(X_train_ben)
    train_sec = round(time.perf_counter() - t0, 3)

    val_scores = compute_anomaly_scores(iso, X_val_ben, schema_path=schema_path)
    threshold_2017 = float(np.quantile(val_scores, 1.0 - float(target_fpr)))
    actual_fpr = float(np.mean(val_scores >= threshold_2017))

    medians, raw_iqrs, eff_iqrs = compute_medians_and_iqrs(X_val_ben, schema_path=schema_path)
    sorted_scores = np.sort(val_scores.astype(np.float32))

    bundle = {
        "model": iso,
        "params": params,
        "feature_order": list(schema["feature_order"]),
        "dtype": str(schema["dtype"]),
        "schema_version": int(schema["version"]),
        "threshold_2017": threshold_2017,
        "target_fpr": float(target_fpr),
        "actual_val_benign_fpr": actual_fpr,
        "train_benign_count": int(len(X_train_ben)),
        "train_time_sec": train_sec,
        "val_benign_medians": medians,
        "val_benign_raw_iqrs": raw_iqrs,
        "val_benign_effective_iqrs": eff_iqrs,
        "sorted_val_benign_scores": sorted_scores,
    }
    model_path = root / "artifacts" / "models" / "layer3_zeroday.joblib"
    meta = save_layer3_artifact(bundle, model_path=model_path, schema_path=schema_path)
    return meta
