# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Layer 2 supervised models (Random Forest & XGBoost), validation tuning, and schema enforcement."""

from __future__ import annotations

from collections.abc import Iterable
import gc
import importlib.metadata as md
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data_pipeline import FEATURE_ORDER, VALID_CLASSES, validate_feature_schema

CLASSES: tuple[str, ...] = VALID_CLASSES
CLASS_TO_IDX: dict[str, int] = {cls: idx for idx, cls in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: cls for idx, cls in enumerate(CLASSES)}
BENIGN_CLASS: str = "BENIGN"
BENIGN_IDX: int = CLASS_TO_IDX[BENIGN_CLASS]

RF_MAX_DEPTH_GRID: tuple[int | None, ...] = (10, 15, 20, 25, None)
XGB_MAX_DEPTH_GRID: tuple[int, ...] = (6, 8, 10)
XGB_N_ESTIMATORS_GRID: tuple[int, ...] = (100, 300)

REFERENCE_THRESHOLD: float = 0.65
THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.50 + 0.01 * i, 2) for i in range(50))
MAX_BENIGN_FPR: float = 0.01
MIN_CLASS_F1_STOP: float = 0.70
MAX_MACRO_F1_STOP: float = 0.995


def get_package_versions() -> dict[str, str]:
    """Return actual installed versions of key packages from importlib.metadata."""
    pkgs = ("pandas", "numpy", "scikit-learn", "xgboost", "shap", "onnx", "skl2onnx", "onnxruntime", "joblib")
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def load_and_validate_schema(schema_path: str | Path = "artifacts/feature_schema.json") -> dict[str, Any]:
    """Validate FEATURE_ORDER and float32 against persisted artifacts/feature_schema.json."""
    return validate_feature_schema(FEATURE_ORDER, "float32", schema_path)


def ensure_float32_features(
    X: pd.DataFrame | np.ndarray,
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> pd.DataFrame:
    """Enforce exact 12-feature order and float32 dtype against feature_schema.json."""
    schema = load_and_validate_schema(schema_path)
    expected_cols = list(schema["feature_order"])
    expected_dtype = np.dtype(schema["dtype"])

    if isinstance(X, pd.DataFrame):
        if list(X.columns) != expected_cols:
            raise ValueError(
                f"Feature columns mismatch: expected {expected_cols!r}, got {list(X.columns)!r}."
            )
        bad_dtypes = {col: str(X[col].dtype) for col in expected_cols if X[col].dtype != expected_dtype}
        if bad_dtypes:
            raise ValueError(
                f"Feature dtype mismatch: all columns must be {expected_dtype.name}, got {bad_dtypes!r}."
            )
        arr = X.to_numpy(dtype=np.float32, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature matrix contains NaN or infinite values.")
        return X

    if isinstance(X, np.ndarray):
        if X.ndim != 2 or X.shape[1] != len(expected_cols):
            raise ValueError(
                f"Feature array must have shape (n, {len(expected_cols)}), got {X.shape}."
            )
        if X.dtype != expected_dtype:
            raise ValueError(
                f"Feature array dtype mismatch: expected {expected_dtype.name}, got {X.dtype.name}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Feature array contains NaN or infinite values.")
        return pd.DataFrame(X, columns=expected_cols, copy=False)

    raise ValueError(f"Expected pandas.DataFrame or numpy.ndarray, got {type(X).__name__}.")


def load_processed_split(
    csv_path: str | Path,
    schema_path: str | Path = "artifacts/feature_schema.json",
    *,
    allow_test: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load ONLY the 12 float32 model features and encoded mapped_label from a processed split CSV.

    Never reads original_row_count or metadata as features. Refuses test split unless allow_test=True.
    """
    path = Path(csv_path)
    if not allow_test and "test" in path.name.lower():
        raise ValueError(
            f"Strict data isolation violation: refusing to load test split {path} when allow_test=False."
        )

    schema = load_and_validate_schema(schema_path)
    feature_cols = list(schema["feature_order"])
    usecols = [*feature_cols, "mapped_label"]
    dtypes = {col: np.float32 for col in feature_cols}

    df = pd.read_csv(path, usecols=usecols, dtype=dtypes, low_memory=False)
    labels_raw = df["mapped_label"].tolist()
    unknown = sorted({lbl for lbl in labels_raw if lbl not in CLASS_TO_IDX})
    if unknown:
        raise ValueError(f"Unknown label(s) in {path}: {unknown!r}")

    y = np.array([CLASS_TO_IDX[lbl] for lbl in labels_raw], dtype=np.int64)
    X = ensure_float32_features(df[feature_cols], schema_path=schema_path)
    return X, y


def compute_balanced_sample_weights(y_train: np.ndarray) -> np.ndarray:
    """Compute balanced sample weights strictly from training class frequencies (never original_row_count)."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError("y_train must be a non-empty 1D array.")
    weights = compute_sample_weight(class_weight="balanced", y=y_arr)
    return np.asarray(weights, dtype=np.float64)


def apply_decision_rule(
    proba: np.ndarray,
    threshold: float = REFERENCE_THRESHOLD,
    classes: tuple[str, ...] = CLASSES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Layer 2 decision rule:

    pred_class = argmax_c P(c), prob = P(pred_class).
    Alert if pred_class != BENIGN and prob >= threshold; otherwise predict BENIGN.
    Returns (final_class_indices, max_probs, alert_mask).
    """
    proba_arr = np.asarray(proba, dtype=np.float64)
    if proba_arr.ndim != 2 or proba_arr.shape[1] != len(classes):
        raise ValueError(
            f"Expected proba shape (n, {len(classes)}), got {proba_arr.shape}."
        )
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold!r}.")

    benign_idx = classes.index(BENIGN_CLASS)
    raw_pred = np.argmax(proba_arr, axis=1)
    max_prob = proba_arr[np.arange(len(proba_arr)), raw_pred]
    alert_mask = (raw_pred != benign_idx) & (max_prob >= float(threshold))
    final_pred = np.where(alert_mask, raw_pred, benign_idx)
    return final_pred, max_prob, alert_mask


def predict_with_threshold(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    threshold: float = REFERENCE_THRESHOLD,
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model.predict_proba on float32-validated X and apply Layer 2 decision rule."""
    X_valid = ensure_float32_features(X, schema_path=schema_path)
    proba = model.predict_proba(X_valid)
    final_idx, max_prob, alert_mask = apply_decision_rule(proba, threshold=threshold, classes=CLASSES)
    pred_labels = np.array([CLASSES[int(i)] for i in final_idx], dtype=object)
    return pred_labels, max_prob, alert_mask


def evaluate_probabilities(
    y_true_idx: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """Evaluate multi-class validation metrics at a specific probability threshold."""
    y_true = np.asarray(y_true_idx, dtype=np.int64)
    final_pred, _, alert_mask = apply_decision_rule(proba, threshold=threshold, classes=classes)

    label_indices = list(range(len(classes)))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true,
        final_pred,
        labels=label_indices,
        zero_division=0,
    )
    macro_f1 = float(f1_score(y_true, final_pred, labels=label_indices, average="macro", zero_division=0))

    benign_idx = classes.index(BENIGN_CLASS)
    benign_mask = y_true == benign_idx
    benign_total = int(np.sum(benign_mask))
    benign_fp = int(np.sum(benign_mask & (final_pred != benign_idx)))
    benign_fpr = float(benign_fp / benign_total) if benign_total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(classes):
        per_class[cls_name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_true, final_pred, labels=label_indices).tolist()
    min_cls = min(per_class.items(), key=lambda kv: kv[1]["f1"])

    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1,
        "benign_fpr": benign_fpr,
        "benign_fp_count": benign_fp,
        "benign_total_count": benign_total,
        "alerts_total": int(np.sum(alert_mask)),
        "min_class_f1": float(min_cls[1]["f1"]),
        "min_class_name": str(min_cls[0]),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def search_best_threshold(
    y_true_idx: np.ndarray,
    proba: np.ndarray,
    thresholds: Iterable[float] = THRESHOLD_GRID,
    max_benign_fpr: float = MAX_BENIGN_FPR,
    reference_threshold: float = REFERENCE_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate reference threshold 0.65 and sweep thresholds to pick best macro-F1 at benign FPR <= 1%."""
    thresh_list = sorted({round(float(t), 4) for t in (*thresholds, reference_threshold)})
    sweep_summary: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    ref_metrics: dict[str, Any] | None = None

    for t in thresh_list:
        metrics = evaluate_probabilities(y_true_idx, proba, threshold=t)
        sweep_summary.append(
            {
                "threshold": metrics["threshold"],
                "macro_f1": metrics["macro_f1"],
                "benign_fpr": metrics["benign_fpr"],
                "min_class_f1": metrics["min_class_f1"],
                "min_class_name": metrics["min_class_name"],
            }
        )
        if abs(t - reference_threshold) < 1e-9:
            ref_metrics = metrics
        if metrics["benign_fpr"] <= max_benign_fpr:
            eligible.append(metrics)

    best_metrics: dict[str, Any] | None = None
    if eligible:
        best_metrics = max(
            eligible,
            key=lambda m: (
                round(m["macro_f1"], 12),
                -round(m["benign_fpr"], 12),
                -abs(m["threshold"] - reference_threshold),
                -m["threshold"],
            ),
        )

    return {
        "reference_065": ref_metrics,
        "best_threshold": best_metrics["threshold"] if best_metrics is not None else None,
        "best_metrics": best_metrics,
        "eligible_threshold_count": len(eligible),
        "sweep_summary": sweep_summary,
    }


def save_model_artifact(
    model: Any,
    model_path: str | Path,
    *,
    model_family: str,
    run_id: str,
    params: dict[str, Any],
    schema_path: str | Path = "artifacts/feature_schema.json",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save joblib model and companion schema metadata JSON immediately after training."""
    schema = load_and_validate_schema(schema_path)
    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out_path)
    size_bytes = int(out_path.stat().st_size)

    meta: dict[str, Any] = {
        "run_id": run_id,
        "model_family": model_family,
        "params": params,
        "feature_order": schema["feature_order"],
        "dtype": schema["dtype"],
        "schema_version": schema["version"],
        "classes": list(CLASSES),
        "model_path": str(out_path),
        "model_file_size_bytes": size_bytes,
        "model_file_size_mb": round(size_bytes / (1024 * 1024), 4),
        "package_versions": get_package_versions(),
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path = out_path.with_suffix(".meta.json")
    with meta_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    return meta


def load_model_artifact(
    model_path: str | Path,
    schema_path: str | Path = "artifacts/feature_schema.json",
    *,
    meta_path: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load a saved joblib model and strictly validate its expected schema against feature_schema.json."""
    schema = load_and_validate_schema(schema_path)
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {m_path}")

    resolved_meta = Path(meta_path) if meta_path is not None else m_path.with_suffix(".meta.json")
    model = joblib.load(m_path)

    meta: dict[str, Any] = {}
    if resolved_meta.exists():
        with resolved_meta.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            raise ValueError(f"Model metadata at {resolved_meta} must be a JSON object.")
        if meta.get("schema_version") != schema["version"]:
            raise ValueError(
                f"Model schema_version mismatch: expected {schema['version']!r}, got {meta.get('schema_version')!r}."
            )
        if meta.get("feature_order") != schema["feature_order"]:
            raise ValueError(
                f"Model feature_order mismatch: expected {schema['feature_order']!r}, got {meta.get('feature_order')!r}."
            )
        if meta.get("dtype") != schema["dtype"]:
            raise ValueError(
                f"Model dtype mismatch: expected {schema['dtype']!r}, got {meta.get('dtype')!r}."
            )

    if hasattr(model, "feature_names_in_"):
        model_features = [str(c) for c in model.feature_names_in_]
        if model_features != schema["feature_order"]:
            raise ValueError(
                f"Model feature_names_in_ mismatch: expected {schema['feature_order']!r}, got {model_features!r}."
            )
    elif not resolved_meta.exists():
        raise ValueError(
            f"Model {m_path} has neither feature_names_in_ nor companion metadata {resolved_meta}."
        )

    return model, meta


def validate_onnx_model_schema(
    onnx_path: str | Path,
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> None:
    """Validate an ONNX model's input tensor dimensionality (12) and dtype (float32) against feature_schema.json."""
    import onnx

    schema = load_and_validate_schema(schema_path)
    model_proto = onnx.load(str(onnx_path))
    if not model_proto.graph.input:
        raise ValueError(f"ONNX model {onnx_path} has no graph inputs.")

    inp = model_proto.graph.input[0]
    tensor_type = inp.type.tensor_type
    if tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(
            f"ONNX input elem_type mismatch: expected FLOAT (1), got {tensor_type.elem_type}."
        )
    dims = tensor_type.shape.dim
    if len(dims) != 2 or dims[1].dim_value != len(schema["feature_order"]):
        got_cols = dims[1].dim_value if len(dims) >= 2 else None
        raise ValueError(
            f"ONNX input shape mismatch: expected [None, {len(schema['feature_order'])}], got rank={len(dims)}, cols={got_cols}."
        )


def select_winning_run(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the winning run with highest validation macro-F1 at benign FPR <= 1% (tie goes to Random Forest)."""
    eligible = [r for r in runs if r["validation"]["best_threshold"] is not None]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda r: (
            round(r["validation"]["best_metrics"]["macro_f1"], 12),
            1 if r["model_family"] == "random_forest" else 0,
            -round(r["validation"]["best_metrics"]["benign_fpr"], 12),
        ),
    )


def evaluate_stop_conditions(
    runs: list[dict[str, Any]],
    candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check validation stop conditions before freezing:
    - No threshold meets benign FPR <= 1%
    - Any class F1 < 0.70 OR macro-F1 > 0.995 on the candidate winning run (or any run).
    """
    reasons: list[str] = []
    flagged_runs: list[dict[str, Any]] = []

    if candidate is None:
        reasons.append("No run achieved validation benign FPR <= 1% (0.01) at any threshold in [0.50, 0.99].")

    for r in runs:
        run_id = r["run_id"]
        best_m = r["validation"]["best_metrics"]
        if best_m is None:
            flagged_runs.append(
                {
                    "run_id": run_id,
                    "reason": "no_threshold_under_1pct_benign_fpr",
                }
            )
            continue

        macro_f1 = best_m["macro_f1"]
        low_classes = {
            cls: m["f1"]
            for cls, m in best_m["per_class"].items()
            if m["f1"] < MIN_CLASS_F1_STOP
        }
        if low_classes or macro_f1 > MAX_MACRO_F1_STOP:
            flagged_runs.append(
                {
                    "run_id": run_id,
                    "threshold": best_m["threshold"],
                    "macro_f1": macro_f1,
                    "benign_fpr": best_m["benign_fpr"],
                    "low_f1_classes": low_classes,
                    "macro_f1_over_0995": macro_f1 > MAX_MACRO_F1_STOP,
                }
            )

    if candidate is not None:
        cand_m = candidate["validation"]["best_metrics"]
        cand_low = {
            cls: m["f1"]
            for cls, m in cand_m["per_class"].items()
            if m["f1"] < MIN_CLASS_F1_STOP
        }
        if cand_low:
            reasons.append(
                f"Candidate winning run {candidate['run_id']} has class F1 < {MIN_CLASS_F1_STOP:.2f}: {cand_low}"
            )
        if cand_m["macro_f1"] > MAX_MACRO_F1_STOP:
            reasons.append(
                f"Candidate winning run {candidate['run_id']} has macro-F1 {cand_m['macro_f1']:.6f} > {MAX_MACRO_F1_STOP:.3f} (leakage check required)."
            )

    if flagged_runs and not reasons:
        reasons.append(
            f"One or more grid runs triggered validation stop thresholds (class F1 < {MIN_CLASS_F1_STOP:.2f}, macro-F1 > {MAX_MACRO_F1_STOP:.3f}, or benign FPR > 1%): "
            f"{[f['run_id'] for f in flagged_runs]}"
        )
    elif flagged_runs:
        reasons.append(
            f"Additional grid runs also triggered stop thresholds: {[f['run_id'] for f in flagged_runs]}"
        )

    return {
        "triggered": len(reasons) > 0 or len(flagged_runs) > 0,
        "reasons": reasons,
        "flagged_runs": flagged_runs,
    }


def _persist_validation_results(results_path: Path, payload: dict[str, Any]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def run_training_and_validation(
    project_root: str | Path = ".",
    *,
    freeze_on_pass: bool = True,
    families: tuple[str, ...] = ("random_forest", "xgboost"),
    resume: bool = False,
) -> dict[str, Any]:
    """Execute RF (5 runs) + XGBoost (6 runs) on train/val ONLY, save each model immediately, and check stop gates."""
    root = Path(project_root).resolve()
    schema_path = root / "artifacts" / "feature_schema.json"
    models_dir = root / "artifacts" / "models"
    results_path = root / "artifacts" / "layer2_validation_results.json"
    train_csv = root / "data" / "processed" / "train.csv"
    val_csv = root / "data" / "processed" / "val.csv"

    schema = load_and_validate_schema(schema_path)
    pkg_versions = get_package_versions()

    X_train, y_train = load_processed_split(train_csv, schema_path=schema_path, allow_test=False)
    X_val, y_val = load_processed_split(val_csv, schema_path=schema_path, allow_test=False)

    assert list(X_train.columns) == schema["feature_order"]
    assert list(X_val.columns) == schema["feature_order"]
    assert "original_row_count" not in X_train.columns

    xgb_sample_weight = compute_balanced_sample_weights(y_train)

    if resume and results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        existing_runs = {r["run_id"]: r for r in payload.get("runs", [])}
    else:
        existing_runs = {}
        payload = {
            "data_isolation": {
                "train_csv": "data/processed/train.csv",
                "val_csv": "data/processed/val.csv",
                "test_touched": False,
                "train_rows": int(len(X_train)),
                "val_rows": int(len(X_val)),
                "train_class_counts": {CLASSES[i]: int(np.sum(y_train == i)) for i in range(len(CLASSES))},
                "val_class_counts": {CLASSES[i]: int(np.sum(y_val == i)) for i in range(len(CLASSES))},
            },
            "feature_schema": schema,
            "package_versions": pkg_versions,
            "decision_rule": "pred_class = argmax_c P(c); alert if pred_class != BENIGN and P(pred_class) >= threshold else BENIGN",
            "threshold_search_grid": {
                "min": THRESHOLD_GRID[0],
                "max": THRESHOLD_GRID[-1],
                "step": 0.01,
                "reference_threshold": REFERENCE_THRESHOLD,
                "max_benign_fpr": MAX_BENIGN_FPR,
            },
            "runs": [],
            "candidate_winner": None,
            "stop_conditions": None,
            "frozen": False,
            "production_artifact": None,
        }
    
    if "random_forest" in families:
      for depth in RF_MAX_DEPTH_GRID:
        depth_tag = "none" if depth is None else str(depth)
        run_id = f"rf_depth_{depth_tag}"
        if resume and run_id in existing_runs and (root / existing_runs[run_id]["model_path"]).exists():
            print(f"[Skipping completed {run_id}]")
            continue
        params = {
            "n_estimators": 100,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "max_depth": depth,
            "n_jobs": -1,
        }
        t0 = time.perf_counter()
        rf = RandomForestClassifier(**params)
        rf.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        model_file = models_dir / f"{run_id}.joblib"
        meta = save_model_artifact(
            rf,
            model_file,
            model_family="random_forest",
            run_id=run_id,
            params=params,
            schema_path=schema_path,
            extra_meta={"train_time_sec": train_sec},
        )

        t1 = time.perf_counter()
        proba_val = rf.predict_proba(X_val)
        val_pred_sec = round(time.perf_counter() - t1, 3)
        val_res = search_best_threshold(y_val, proba_val)

        run_record = {
            "run_id": run_id,
            "model_family": "random_forest",
            "params": params,
            "sample_weight_mode": "class_weight=balanced_subsample",
            "train_time_sec": train_sec,
            "val_predict_time_sec": val_pred_sec,
            "model_path": str(model_file.relative_to(root)),
            "model_file_size_bytes": meta["model_file_size_bytes"],
            "model_file_size_mb": meta["model_file_size_mb"],
            "validation": val_res,
        }
        payload["runs"].append(run_record)
        _persist_validation_results(results_path, payload)

        best_m = val_res["best_metrics"]
        print(
            f"[Saved {run_id}] size={meta['model_file_size_mb']:.2f} MB | train={train_sec:.1f}s | "
            f"0.65 macroF1={val_res['reference_065']['macro_f1']:.4f}, fpr={val_res['reference_065']['benign_fpr']:.4%} | "
            + (
                f"best t={val_res['best_threshold']:.2f}: macroF1={best_m['macro_f1']:.4f}, fpr={best_m['benign_fpr']:.4%}, "
                f"min_cls={best_m['min_class_name']}({best_m['min_class_f1']:.4f})"
                if best_m is not None
                else "NO threshold <= 1% benign FPR"
            )
        )
        del rf, proba_val
        gc.collect()

    if "xgboost" in families:
      for depth in XGB_MAX_DEPTH_GRID:
        for n_est in XGB_N_ESTIMATORS_GRID:
            run_id = f"xgb_depth_{depth}_est_{n_est}"
            if resume and run_id in existing_runs and (root / existing_runs[run_id]["model_path"]).exists():
                print(f"[Skipping completed {run_id}]")
                continue
            params = {
                "tree_method": "hist",
                "random_state": 42,
                "max_depth": depth,
                "n_estimators": n_est,
                "n_jobs": -1,
            }
            t0 = time.perf_counter()
            xgb = XGBClassifier(**params)
            xgb.fit(X_train, y_train, sample_weight=xgb_sample_weight)
            train_sec = round(time.perf_counter() - t0, 3)

            model_file = models_dir / f"{run_id}.joblib"
            meta = save_model_artifact(
                xgb,
                model_file,
                model_family="xgboost",
                run_id=run_id,
                params=params,
                schema_path=schema_path,
                extra_meta={
                    "train_time_sec": train_sec,
                    "sample_weight_mode": "compute_sample_weight('balanced', y_train)",
                },
            )

            t1 = time.perf_counter()
            proba_val = xgb.predict_proba(X_val)
            val_pred_sec = round(time.perf_counter() - t1, 3)
            val_res = search_best_threshold(y_val, proba_val)

            run_record = {
                "run_id": run_id,
                "model_family": "xgboost",
                "params": params,
                "sample_weight_mode": "compute_sample_weight('balanced', y_train)",
                "train_time_sec": train_sec,
                "val_predict_time_sec": val_pred_sec,
                "model_path": str(model_file.relative_to(root)),
                "model_file_size_bytes": meta["model_file_size_bytes"],
                "model_file_size_mb": meta["model_file_size_mb"],
                "validation": val_res,
            }
            payload["runs"].append(run_record)
            _persist_validation_results(results_path, payload)

            best_m = val_res["best_metrics"]
            print(
                f"[Saved {run_id}] size={meta['model_file_size_mb']:.2f} MB | train={train_sec:.1f}s | "
                f"0.65 macroF1={val_res['reference_065']['macro_f1']:.4f}, fpr={val_res['reference_065']['benign_fpr']:.4%} | "
                + (
                    f"best t={val_res['best_threshold']:.2f}: macroF1={best_m['macro_f1']:.4f}, fpr={best_m['benign_fpr']:.4%}, "
                    f"min_cls={best_m['min_class_name']}({best_m['min_class_f1']:.4f})"
                    if best_m is not None
                    else "NO threshold <= 1% benign FPR"
                )
            )
            del xgb, proba_val
            gc.collect()

    winner = select_winning_run(payload["runs"])
    if winner is not None:
        payload["candidate_winner"] = {
            "run_id": winner["run_id"],
            "model_family": winner["model_family"],
            "params": winner["params"],
            "chosen_threshold": winner["validation"]["best_threshold"],
            "macro_f1": winner["validation"]["best_metrics"]["macro_f1"],
            "benign_fpr": winner["validation"]["best_metrics"]["benign_fpr"],
            "min_class_name": winner["validation"]["best_metrics"]["min_class_name"],
            "min_class_f1": winner["validation"]["best_metrics"]["min_class_f1"],
        }

    stop_info = evaluate_stop_conditions(payload["runs"], winner)
    payload["stop_conditions"] = stop_info

    if not stop_info["triggered"] and freeze_on_pass and winner is not None:
        prod_src = root / winner["model_path"]
        prod_dst = models_dir / "layer2_production.joblib"
        prod_model, prod_meta = load_model_artifact(prod_src, schema_path=schema_path)
        save_model_artifact(
            prod_model,
            prod_dst,
            model_family=winner["model_family"],
            run_id=winner["run_id"],
            params=winner["params"],
            schema_path=schema_path,
            extra_meta={
                "frozen_threshold": winner["validation"]["best_threshold"],
                "validation_macro_f1": winner["validation"]["best_metrics"]["macro_f1"],
                "validation_benign_fpr": winner["validation"]["best_metrics"]["benign_fpr"],
                "source_model_path": winner["model_path"],
            },
        )
        onnx_info = None
        if winner["model_family"] == "random_forest":
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType

            onx = convert_sklearn(
                prod_model,
                initial_types=[("float_input", FloatTensorType([None, len(FEATURE_ORDER)]))],
                options={id(prod_model): {"zipmap": False}},
            )
            onnx_path = models_dir / "layer2_production.onnx"
            onnx_path.write_bytes(onx.SerializeToString())
            validate_onnx_model_schema(onnx_path, schema_path=schema_path)
            onnx_info = {
                "onnx_path": str(onnx_path.relative_to(root)),
                "onnx_size_bytes": int(onnx_path.stat().st_size),
                "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 4),
            }
        payload["frozen"] = True
        payload["production_artifact"] = {
            "run_id": winner["run_id"],
            "model_path": str(prod_dst.relative_to(root)),
            "threshold": winner["validation"]["best_threshold"],
            "onnx": onnx_info,
        }

    _persist_validation_results(results_path, payload)
    return payload
