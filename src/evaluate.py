# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Single-pass final test evaluation and performance benchmarking."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support
from xgboost import XGBClassifier
import yaml

from src.data_pipeline import (
    BASE_FIELDS,
    FEATURE_ORDER,
    VALID_CLASSES,
    _compute_features_arrays,
    _fast_ipv4_mask,
    _fast_protocol_series,
    _features_byte_view,
    _parse_base_fields_mask_and_arrays,
    map_labels,
    resolve_conflicts,
)
from src.layer1_rules import Layer1RuleEngine
from src.layer2_supervised import (
    BENIGN_CLASS,
    CLASSES,
    CLASS_TO_IDX,
    apply_decision_rule,
    compute_balanced_sample_weights,
    ensure_float32_features,
    get_package_versions,
    load_model_artifact,
    load_processed_split,
)
from src.layer3_zeroday import compute_anomaly_scores, load_layer3_artifact

CONFUSION_PRED_LABELS: tuple[str, ...] = (*CLASSES, "UNKNOWN")


def compute_classification_report(
    y_true_labels: np.ndarray,
    y_pred_labels: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-class P/R/F1/support, 6-class macro-F1, MCC, benign FPR, confusion matrix (+UNKNOWN), and UNKNOWN capture."""
    y_true = np.asarray(y_true_labels, dtype=object)
    y_pred = np.asarray(y_pred_labels, dtype=object)
    w = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(CLASSES),
        sample_weight=w,
        zero_division=0,
    )
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=list(CLASSES), average="macro", sample_weight=w, zero_division=0)
    )
    mcc = float(matthews_corrcoef(y_true, y_pred, sample_weight=w))

    ben_mask = y_true == BENIGN_CLASS
    if w is None:
        ben_total = int(np.sum(ben_mask))
        ben_fp = int(np.sum(ben_mask & (y_pred != BENIGN_CLASS)))
    else:
        ben_total = int(round(float(np.sum(w[ben_mask]))))
        ben_fp = int(round(float(np.sum(w[ben_mask & (y_pred != BENIGN_CLASS)]))))
    benign_fpr = float(ben_fp / ben_total) if ben_total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    for i, cls in enumerate(CLASSES):
        per_class[cls] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(round(float(sup[i]))),
        }

    cm_full = confusion_matrix(
        y_true,
        y_pred,
        labels=list(CONFUSION_PRED_LABELS),
        sample_weight=w,
    )
    cm_6x7 = [[int(round(float(v))) for v in row] for row in cm_full[: len(CLASSES), :]]

    unk_mask = y_pred == "UNKNOWN"
    atk_mask = y_true != BENIGN_CLASS
    if w is None:
        unk_total = int(np.sum(unk_mask))
        unk_on_attacks = int(np.sum(atk_mask & unk_mask))
        atk_total = int(np.sum(atk_mask))
        unk_on_benign = int(np.sum(ben_mask & unk_mask))
        unk_by_true = {cls: int(np.sum((y_true == cls) & unk_mask)) for cls in CLASSES}
        cls_totals = {cls: int(np.sum(y_true == cls)) for cls in CLASSES}
    else:
        unk_total = int(round(float(np.sum(w[unk_mask]))))
        unk_on_attacks = int(round(float(np.sum(w[atk_mask & unk_mask]))))
        atk_total = int(round(float(np.sum(w[atk_mask]))))
        unk_on_benign = int(round(float(np.sum(w[ben_mask & unk_mask]))))
        unk_by_true = {cls: int(round(float(np.sum(w[(y_true == cls) & unk_mask])))) for cls in CLASSES}
        cls_totals = {cls: int(round(float(np.sum(w[y_true == cls])))) for cls in CLASSES}

    unknown_capture = {
        "unknown_predicted_total": unk_total,
        "unknown_on_attacks": unk_on_attacks,
        "total_attacks": atk_total,
        "attack_unknown_capture_rate": float(unk_on_attacks / atk_total) if atk_total > 0 else 0.0,
        "unknown_on_benign": unk_on_benign,
        "unknown_rate_by_true_class": {
            cls: (float(unk_by_true[cls] / cls_totals[cls]) if cls_totals[cls] > 0 else 0.0)
            for cls in CLASSES
        },
        "unknown_counts_by_true_class": unk_by_true,
    }

    return {
        "macro_f1_6class": macro_f1,
        "mcc": mcc,
        "benign_fpr": benign_fpr,
        "benign_fp_count": ben_fp,
        "benign_total_count": ben_total,
        "per_class": per_class,
        "confusion_matrix_rows": list(CLASSES),
        "confusion_matrix_cols": list(CONFUSION_PRED_LABELS),
        "confusion_matrix": cm_6x7,
        "unknown_capture": unknown_capture,
    }


def _reconstruct_pre_dedup_chronological_flows(project_root: Path) -> pd.DataFrame:
    """Reconstruct exact pre-dedup chronological flows matching data_pipeline rules."""
    cfg = yaml.safe_load((project_root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cols_cfg = yaml.safe_load((project_root / cfg["paths"]["columns_config"]).read_text(encoding="utf-8"))
    labels_cfg = yaml.safe_load((project_root / cfg["paths"]["labels_config"]).read_text(encoding="utf-8"))

    raw_dir = project_root / cfg["paths"]["raw_data_dir"]
    base_map = cols_cfg["base_fields"]
    meta_map = cols_cfg["metadata"]
    label_col = cols_cfg["label_column"]

    base_cols = [base_map[f] for f in BASE_FIELDS]
    req_cols = [
        meta_map["src_ip"],
        meta_map["dst_ip"],
        meta_map["dst_port"],
        meta_map["protocol"],
        meta_map["timestamp"],
        *base_cols,
        label_col,
    ]

    frames = []
    for csv_path in sorted(raw_dir.glob("*.csv"), key=lambda p: p.name):
        part = pd.read_csv(csv_path, usecols=req_cols, low_memory=False)
        part["row_id"] = [f"{csv_path.name}:{i}" for i in range(len(part))]
        frames.append(part)

    df = pd.concat(frames, axis=0, ignore_index=True)
    del frames

    df["mapped_label"] = map_labels(df[label_col], labels_cfg)
    df = df.loc[df["mapped_label"] != labels_cfg.get("exclude_label", "insufficient_support")].reset_index(drop=True)

    norm_proto = _fast_protocol_series(df[meta_map["protocol"]])
    df = df.loc[norm_proto.isin({"TCP", "UDP"}).to_numpy()].reset_index(drop=True)

    ipv4_ok = _fast_ipv4_mask(df[meta_map["src_ip"]]) & _fast_ipv4_mask(df[meta_map["dst_ip"]])
    df = df.loc[ipv4_ok].reset_index(drop=True)

    base_ok, base_arrs = _parse_base_fields_mask_and_arrays(df, base_map)
    df = df.loc[base_ok].reset_index(drop=True)
    base_arrs = [a[base_ok] for a in base_arrs]

    feats = _compute_features_arrays(*base_arrs, raise_on_nonfinite=False)
    fin_ok = np.all(np.isfinite(feats), axis=1)
    df = df.loc[fin_ok].reset_index(drop=True)
    feats = feats[fin_ok]

    fvec = _features_byte_view(feats)
    _, fids = np.unique(fvec, return_inverse=True)
    keep_step4, _ = resolve_conflicts(
        df["mapped_label"],
        fids,
        majority_threshold=float(cfg["data"]["conflict_majority_threshold"]),
        classes=VALID_CLASSES,
    )
    df = df.loc[keep_step4].reset_index(drop=True)
    fvec = fvec[keep_step4]
    df["_fvec_bytes"] = [bytes(v) for v in fvec]

    df["_ts_ns"] = pd.to_datetime(df[meta_map["timestamp"]], format="mixed").astype("int64")
    df = df.sort_values(["_ts_ns", "row_id"], kind="mergesort").reset_index(drop=True)
    return df


def _arbitrate_arrays(
    l1_alert: np.ndarray,
    l1_pred: np.ndarray,
    l2_alert: np.ndarray,
    l2_pred: np.ndarray,
    l3_alert: np.ndarray,
) -> np.ndarray:
    """Vectorized arbitration matching IncidentEngine:
    L1 > L2 (except L1 UNKNOWN overridden by L2 specific class), L3 only if neither L1 nor L2 alerted.
    """
    n = len(l1_alert)
    out = np.full(n, BENIGN_CLASS, dtype=object)

    l1_specific = l1_alert & (l1_pred != "UNKNOWN")
    l1_unknown = l1_alert & (l1_pred == "UNKNOWN")

    out[l1_specific] = l1_pred[l1_specific]

    l2_wins = (~l1_specific) & l2_alert
    out[l2_wins] = l2_pred[l2_wins]

    l1_unk_wins = l1_unknown & (~l2_alert)
    out[l1_unk_wins] = "UNKNOWN"

    l3_wins = (~l1_alert) & (~l2_alert) & l3_alert
    out[l3_wins] = "UNKNOWN"
    return out


def _measure_model_peak_ram_subprocess(
    project_root: Path,
    model_kind: str,
    model_rel_path: str,
    test_csv_rel: str,
    n_sample: int = 1000,
) -> float:
    """Measure peak RSS (MB) in an isolated subprocess during model load + inference."""
    code = f"""
import resource, numpy as np, pandas as pd
from pathlib import Path
import joblib
root = Path({str(project_root)!r})
cols = {list(FEATURE_ORDER)!r}
X_df = pd.read_csv(root / {test_csv_rel!r}, usecols=cols, dtype={{c: np.float32 for c in cols}}, nrows={n_sample})
kind = {model_kind!r}
mpath = root / {model_rel_path!r}
if kind == "onnx":
    import onnxruntime as ort
    sess = ort.InferenceSession(str(mpath), providers=["CPUExecutionProvider"])
    arr = X_df.to_numpy(dtype=np.float32)
    _ = sess.run(None, {{"float_input": arr}})
else:
    m = joblib.load(mpath)
    _ = m.predict_proba(X_df)
ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(round(ru / 1024.0, 4))
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return float(res.stdout.strip().splitlines()[-1])


def _benchmark_performance(
    project_root: Path,
    X_test: pd.DataFrame,
    l2_model: Any,
    l2_alert_mask: np.ndarray,
) -> dict[str, Any]:
    """Benchmark rf_depth_20, xgb_depth_10_est_300, rf_depth_20.onnx, and SHAP TreeExplainer separately."""
    import onnxruntime as ort

    schema_path = project_root / "artifacts" / "feature_schema.json"
    X_bench_1k = X_test.iloc[:1000].copy()
    X_bench_1k_np = X_bench_1k.to_numpy(dtype=np.float32)
    n_single = 500
    n_full = len(X_test)

    models_spec = [
        ("rf_depth_20", "sklearn_rf", "artifacts/models/rf_depth_20.joblib"),
        ("xgb_depth_10_est_300", "xgboost", "artifacts/models/layer2_production.joblib"),
        ("rf_depth_20_onnx", "onnx", "artifacts/models/rf_depth_20.onnx"),
    ]

    results: dict[str, Any] = {}
    for name, kind, rel_path in models_spec:
        m_path = project_root / rel_path
        size_bytes = int(m_path.stat().st_size)
        size_mb = round(size_bytes / (1024 * 1024), 4)

        if kind == "onnx":
            sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
            _ = sess.run(None, {"float_input": X_bench_1k_np[:10]})
            lat_ms = []
            for i in range(n_single):
                row_np = X_bench_1k_np[i : i + 1]
                t0 = time.perf_counter()
                _ = sess.run(None, {"float_input": row_np})
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            X_full_np = X_test.to_numpy(dtype=np.float32)
            tb0 = time.perf_counter()
            _ = sess.run(None, {"float_input": X_full_np})
            batch_sec = time.perf_counter() - tb0
            del sess, X_full_np
        else:
            m = l2_model if name == "xgb_depth_10_est_300" else load_model_artifact(m_path, schema_path=schema_path)[0]
            _ = m.predict_proba(X_bench_1k.iloc[:10])
            lat_ms = []
            for i in range(n_single):
                row_df = X_bench_1k.iloc[i : i + 1]
                t0 = time.perf_counter()
                _ = m.predict_proba(row_df)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            tb0 = time.perf_counter()
            _ = m.predict_proba(X_test)
            batch_sec = time.perf_counter() - tb0
            if name != "xgb_depth_10_est_300":
                del m
        gc.collect()

        lat_arr = np.asarray(lat_ms, dtype=np.float64)
        mean_ms = float(np.mean(lat_arr))
        p95_ms = float(np.percentile(lat_arr, 95))
        single_fps = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0
        batch_fps = float(n_full / batch_sec) if batch_sec > 0 else 0.0
        peak_ram_mb = _measure_model_peak_ram_subprocess(project_root, kind, rel_path, "data/processed/test.csv", n_sample=1000)

        results[name] = {
            "model_path": rel_path,
            "model_size_bytes": size_bytes,
            "model_size_mb": size_mb,
            "single_flow_samples": n_single,
            "single_flow_mean_latency_ms": round(mean_ms, 4),
            "single_flow_p95_latency_ms": round(p95_ms, 4),
            "single_flow_flows_per_sec": round(single_fps, 2),
            "batch_test_rows": n_full,
            "batch_total_sec": round(batch_sec, 4),
            "batch_flows_per_sec": round(batch_fps, 2),
            "batch_mean_latency_ms_per_flow": round((batch_sec * 1000.0) / n_full, 6),
            "peak_ram_mb_subprocess": peak_ram_mb,
        }

    t_init0 = time.perf_counter()
    explainer = shap.TreeExplainer(l2_model)
    shap_init_sec = time.perf_counter() - t_init0

    alert_indices = np.flatnonzero(l2_alert_mask)[:200]
    shap_lat_ms = []
    for idx in alert_indices:
        row_df = X_test.iloc[int(idx) : int(idx) + 1]
        ts0 = time.perf_counter()
        _ = explainer.shap_values(row_df)
        shap_lat_ms.append((time.perf_counter() - ts0) * 1000.0)

    shap_arr = np.asarray(shap_lat_ms, dtype=np.float64)
    results["shap_tree_explainer"] = {
        "explainer_init_sec": round(shap_init_sec, 4),
        "alert_samples": int(len(shap_arr)),
        "mean_latency_ms_per_alert": round(float(np.mean(shap_arr)), 4) if len(shap_arr) else 0.0,
        "p95_latency_ms_per_alert": round(float(np.percentile(shap_arr, 95)), 4) if len(shap_arr) else 0.0,
    }
    return results


def run_final_test_evaluation(project_root: str | Path = ".") -> dict[str, Any]:
    """Run single-pass final evaluation on test.csv + unseen-attack test + performance benchmarks."""
    root = Path(project_root).resolve()
    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    schema_path = root / cfg["paths"]["feature_schema"]
    rules_path = root / cfg["paths"]["rules_config"]

    test_csv = root / cfg["paths"]["processed_dir"] / "test.csv"
    test_full_df = pd.read_csv(test_csv, low_memory=False)
    for col in FEATURE_ORDER:
        test_full_df[col] = test_full_df[col].astype(np.float32)

    X_test = ensure_float32_features(test_full_df[list(FEATURE_ORDER)], schema_path=schema_path)
    y_test_labels = test_full_df["mapped_label"].to_numpy(dtype=object)
    test_weights = test_full_df["original_row_count"].to_numpy(dtype=np.float64)

    l2_model, l2_meta = load_model_artifact(root / cfg["layer2"]["active_model_path"], schema_path=schema_path)
    l2_threshold = float(cfg["layer2"]["threshold"])

    l3_bundle, l3_meta = load_layer3_artifact(root / cfg["paths"]["layer3_model"], schema_path=schema_path)
    l3_model = l3_bundle["model"]
    l3_threshold = float(l3_bundle["threshold_2017"])

    l2_proba = l2_model.predict_proba(X_test)
    l2_pred_idx, _, l2_alert_vec = apply_decision_rule(l2_proba, threshold=l2_threshold, classes=CLASSES)
    l2_pred_vec = np.array([CLASSES[int(i)] for i in l2_pred_idx], dtype=object)

    l3_scores = compute_anomaly_scores(l3_model, X_test, schema_path=schema_path)
    l3_alert_vec = l3_scores >= l3_threshold
    l3_pred_vec = np.where(l3_alert_vec, "UNKNOWN", BENIGN_CLASS).astype(object)

    pre_df = _reconstruct_pre_dedup_chronological_flows(root)
    l1_engine = Layer1RuleEngine(rules_path)
    l1_alert_all, l1_pred_all, _ = l1_engine.evaluate_offline_dataframe(pre_df, mode="replay")

    test_fvec_bytes = [bytes(v) for v in _features_byte_view(X_test.to_numpy(dtype=np.float32))]
    test_fvec_to_idx = {b: i for i, b in enumerate(test_fvec_bytes)}
    mapped_test_idx = pre_df["_fvec_bytes"].map(test_fvec_to_idx)
    in_test_mask = mapped_test_idx.notna().to_numpy()

    orig_test_indices = mapped_test_idx.loc[in_test_mask].astype(int).to_numpy()
    orig_true_labels = y_test_labels[orig_test_indices]
    assert len(orig_test_indices) == int(test_weights.sum()), (
        f"Pre-dedup test original row count mismatch: {len(orig_test_indices)} vs {int(test_weights.sum())}"
    )

    l1_alert_orig = l1_alert_all[in_test_mask]
    l1_pred_orig = l1_pred_all[in_test_mask]
    l2_alert_orig = l2_alert_vec[orig_test_indices]
    l2_pred_orig = l2_pred_vec[orig_test_indices]
    l3_alert_orig = l3_alert_vec[orig_test_indices]
    l3_pred_orig = l3_pred_vec[orig_test_indices]

    pre_rowid_to_pos = {rid: pos for pos, rid in enumerate(pre_df["row_id"].tolist())}
    test_rep_pos = np.array([pre_rowid_to_pos[rid] for rid in test_full_df["row_id"].tolist()], dtype=np.int64)
    l1_alert_vec = l1_alert_all[test_rep_pos]
    l1_pred_vec = l1_pred_all[test_rep_pos]

    full_pred_vec = _arbitrate_arrays(l1_alert_vec, l1_pred_vec, l2_alert_vec, l2_pred_vec, l3_alert_vec)
    full_pred_orig = _arbitrate_arrays(l1_alert_orig, l1_pred_orig, l2_alert_orig, l2_pred_orig, l3_alert_orig)

    l12_pred_vec = _arbitrate_arrays(l1_alert_vec, l1_pred_vec, l2_alert_vec, l2_pred_vec, np.zeros_like(l3_alert_vec))
    l12_pred_orig = _arbitrate_arrays(l1_alert_orig, l1_pred_orig, l2_alert_orig, l2_pred_orig, np.zeros_like(l3_alert_orig))

    del pre_df
    gc.collect()

    live_only_note = {"R3_SYN_BURST": "N/A (live-only)", "R4_BAD_FLAGS": "N/A (live-only)"}

    per_unique_vector_reports = {
        "layer1": {**compute_classification_report(y_test_labels, l1_pred_vec), "live_only_rules": live_only_note},
        "layer2": compute_classification_report(y_test_labels, l2_pred_vec),
        "layer3_standalone": compute_classification_report(y_test_labels, l3_pred_vec),
        "layers_1_plus_2": compute_classification_report(y_test_labels, l12_pred_vec),
        "full_pipeline": compute_classification_report(y_test_labels, full_pred_vec),
    }

    weighted_reports = {
        "layer1": {**compute_classification_report(orig_true_labels, l1_pred_orig, sample_weight=None), "live_only_rules": live_only_note},
        "layer2": compute_classification_report(y_test_labels, l2_pred_vec, sample_weight=test_weights),
        "layer3_standalone": compute_classification_report(y_test_labels, l3_pred_vec, sample_weight=test_weights),
        "layers_1_plus_2": compute_classification_report(orig_true_labels, l12_pred_orig, sample_weight=None),
        "full_pipeline": compute_classification_report(orig_true_labels, full_pred_orig, sample_weight=None),
    }

    X_train, y_train = load_processed_split(root / "data" / "processed" / "train.csv", schema_path=schema_path, allow_test=False)
    ps_idx = CLASS_TO_IDX["PORTSCAN"]
    keep_no_ps = y_train != ps_idx
    X_train_no_ps = X_train.loc[keep_no_ps].reset_index(drop=True)
    y_train_no_ps_orig = y_train[keep_no_ps]

    present_classes = [c for c in CLASSES if c != "PORTSCAN"]
    sub_map = {CLASS_TO_IDX[c]: i for i, c in enumerate(present_classes)}
    y_train_sub = np.array([sub_map[int(v)] for v in y_train_no_ps_orig], dtype=np.int64)
    w_no_ps = compute_balanced_sample_weights(y_train_sub)

    xgb_no_ps = XGBClassifier(
        tree_method="hist",
        random_state=42,
        max_depth=10,
        n_estimators=300,
        n_jobs=-1,
    )
    t_unseen0 = time.perf_counter()
    xgb_no_ps.fit(X_train_no_ps, y_train_sub, sample_weight=w_no_ps)
    unseen_train_sec = round(time.perf_counter() - t_unseen0, 3)

    proba_no_ps = xgb_no_ps.predict_proba(X_test)
    sub_pred_idx, _, sub_alert = apply_decision_rule(proba_no_ps, threshold=l2_threshold, classes=tuple(present_classes))
    sub_pred_labels = np.array([present_classes[int(i)] for i in sub_pred_idx], dtype=object)

    ps_mask = y_test_labels == "PORTSCAN"
    ben_mask = y_test_labels == BENIGN_CLASS

    def _unseen_summary(weights: np.ndarray | None) -> dict[str, Any]:
        if weights is None:
            ps_tot = int(np.sum(ps_mask))
            ps_flagged_other = int(np.sum(ps_mask & sub_alert))
            ps_rem_mask = ps_mask & (~sub_alert)
            ps_rem_tot = int(np.sum(ps_rem_mask))
            ps_l3_caught = int(np.sum(ps_rem_mask & l3_alert_vec))
            ben_tot = int(np.sum(ben_mask))
            ben_fp_l2 = int(np.sum(ben_mask & sub_alert))
            ben_fp_l2_l3 = int(np.sum(ben_mask & (sub_alert | l3_alert_vec)))
            flagged_breakdown = {
                cls: int(np.sum(ps_mask & sub_alert & (sub_pred_labels == cls)))
                for cls in present_classes if cls != BENIGN_CLASS
            }
        else:
            ps_tot = int(round(float(np.sum(weights[ps_mask]))))
            ps_flagged_other = int(round(float(np.sum(weights[ps_mask & sub_alert]))))
            ps_rem_mask = ps_mask & (~sub_alert)
            ps_rem_tot = int(round(float(np.sum(weights[ps_rem_mask]))))
            ps_l3_caught = int(round(float(np.sum(weights[ps_rem_mask & l3_alert_vec]))))
            ben_tot = int(round(float(np.sum(weights[ben_mask]))))
            ben_fp_l2 = int(round(float(np.sum(weights[ben_mask & sub_alert]))))
            ben_fp_l2_l3 = int(round(float(np.sum(weights[ben_mask & (sub_alert | l3_alert_vec)]))))
            flagged_breakdown = {
                cls: int(round(float(np.sum(weights[ps_mask & sub_alert & (sub_pred_labels == cls)]))))
                for cls in present_classes if cls != BENIGN_CLASS
            }
        return {
            "portscan_total": ps_tot,
            "flagged_as_other_attack_count": ps_flagged_other,
            "flagged_as_other_attack_rate": float(ps_flagged_other / ps_tot) if ps_tot > 0 else 0.0,
            "flagged_class_breakdown": flagged_breakdown,
            "remaining_not_flagged_by_l2": ps_rem_tot,
            "caught_by_layer3_among_remaining_count": ps_l3_caught,
            "caught_by_layer3_among_remaining_rate": float(ps_l3_caught / ps_rem_tot) if ps_rem_tot > 0 else 0.0,
            "total_caught_l2_or_l3_count": ps_flagged_other + ps_l3_caught,
            "total_caught_l2_or_l3_rate": float((ps_flagged_other + ps_l3_caught) / ps_tot) if ps_tot > 0 else 0.0,
            "benign_total": ben_tot,
            "benign_fpr_l2_no_portscan": float(ben_fp_l2 / ben_tot) if ben_tot > 0 else 0.0,
            "benign_fpr_l2_plus_l3": float(ben_fp_l2_l3 / ben_tot) if ben_tot > 0 else 0.0,
        }

    unseen_attack_test = {
        "model_family": "xgboost",
        "params": {"tree_method": "hist", "random_state": 42, "max_depth": 10, "n_estimators": 300, "n_jobs": -1},
        "excluded_class": "PORTSCAN",
        "threshold": l2_threshold,
        "train_rows_without_portscan": int(len(X_train_no_ps)),
        "train_time_sec": unseen_train_sec,
        "per_unique_vector": _unseen_summary(None),
        "weighted_by_original_row_count": _unseen_summary(test_weights),
    }

    del X_train, X_train_no_ps, xgb_no_ps
    gc.collect()

    performance = _benchmark_performance(root, X_test, l2_model, l2_alert_vec)

    explainer_global = shap.TreeExplainer(l2_model)
    sample_n = min(2000, len(X_test))
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_test), size=sample_n, replace=False)
    sv_global = explainer_global.shap_values(X_test.iloc[sample_idx])
    if isinstance(sv_global, list):
        mean_abs = np.mean([np.mean(np.abs(a), axis=0) for a in sv_global], axis=0)
    else:
        arr_sv = np.asarray(sv_global)
        if arr_sv.ndim == 3:
            mean_abs = np.mean(np.abs(arr_sv), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(arr_sv), axis=0)
    global_shap = [
        {"feature": feat, "mean_abs_shap": round(float(mean_abs[i]), 6)}
        for i, feat in enumerate(FEATURE_ORDER)
    ]
    global_shap.sort(key=lambda d: -d["mean_abs_shap"])

    results = {
        "package_versions": get_package_versions(),
        "frozen_config": {
            "layer2_run_id": cfg["layer2"]["active_run_id"],
            "layer2_model_path": cfg["layer2"]["active_model_path"],
            "layer2_threshold": l2_threshold,
            "layer3_model_path": cfg["paths"]["layer3_model"],
            "layer3_threshold_2017": l3_threshold,
            "note": "Frozen Layer 2 threshold 0.99 is very strict.",
        },
        "test_counts": {
            "unique_vectors": int(len(test_full_df)),
            "original_rows_sum": int(test_weights.sum()),
            "per_class_unique_vectors": {cls: int(np.sum(y_test_labels == cls)) for cls in CLASSES},
            "per_class_original_rows": {cls: int(round(float(np.sum(test_weights[y_test_labels == cls])))) for cls in CLASSES},
        },
        "per_unique_vector": per_unique_vector_reports,
        "weighted_by_original_row_count": weighted_reports,
        "unseen_attack_test": unseen_attack_test,
        "performance": performance,
        "global_shap_importance": global_shap,
    }

    out_path = root / cfg["paths"]["benchmark_results"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    return results
