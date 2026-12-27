# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Deterministic data pipeline and shared feature derivation."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Mapping
import ipaddress
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import yaml

BASE_FIELDS: tuple[str, ...] = (
    "duration_us",
    "fwd_pkts",
    "bwd_pkts",
    "fwd_bytes",
    "bwd_bytes",
    "syn_cnt",
    "rst_cnt",
)

FEATURE_ORDER: tuple[str, ...] = (
    "flow_duration_us",
    "tot_fwd_pkts",
    "tot_bwd_pkts",
    "totlen_fwd_bytes",
    "totlen_bwd_bytes",
    "flow_bytes_per_s",
    "flow_pkts_per_s",
    "fwd_pkt_len_mean",
    "bwd_pkt_len_mean",
    "flow_iat_mean_us",
    "syn_flag_cnt",
    "rst_flag_cnt",
)

VALID_CLASSES: tuple[str, ...] = (
    "BENIGN",
    "DOS_DDOS",
    "PORTSCAN",
    "BRUTE_FORCE",
    "WEB_ATTACK",
    "BOTNET",
)

INSUFFICIENT_SUPPORT_LABEL: str = "insufficient_support"

_UNSET = object()


def _check_not_bool_scalar(value: Any, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Base field {name!r} must be numeric, got bool ({value!r}).")


def _to_float64_scalar(value: Any, name: str) -> float:
    _check_not_bool_scalar(value, name)
    if value is None:
        raise ValueError(f"Base field {name!r} must not be None.")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Base field {name!r} could not be cast to float64: {value!r}") from exc
    if arr.ndim != 0:
        raise ValueError(f"Base field {name!r} must be a scalar, got shape {arr.shape}.")
    val = float(arr.item())
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Base field {name!r} must be finite and >= 0, got {val!r}.")
    return val


def _series_to_float64_array(series: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Base field column {name!r} must be numeric, got boolean dtype.")
    if pd.api.types.is_object_dtype(series.dtype):
        for val in series:
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(f"Base field column {name!r} contains boolean value {val!r}.")
    try:
        if isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
            arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            arr = np.asarray(series.to_numpy(), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Base field column {name!r} could not be cast to float64.") from exc
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"Base field column {name!r} contains NaN, inf, or negative values.")
    return arr


def _compute_features_arrays(
    duration_us: np.ndarray,
    fwd_pkts: np.ndarray,
    bwd_pkts: np.ndarray,
    fwd_bytes: np.ndarray,
    bwd_bytes: np.ndarray,
    syn_cnt: np.ndarray,
    rst_cnt: np.ndarray,
    *,
    raise_on_nonfinite: bool = True,
) -> np.ndarray:
    """Compute the 12 derived features in float64 and cast to float32."""
    n = len(duration_us)
    if n == 0:
        return np.empty((0, len(FEATURE_ORDER)), dtype=np.float32)

    out64 = np.empty((n, len(FEATURE_ORDER)), dtype=np.float64)
    tot_pkts = fwd_pkts + bwd_pkts
    tot_bytes = fwd_bytes + bwd_bytes
    duration_sec = duration_us / 1e6

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        flow_bytes_per_s = np.zeros(n, dtype=np.float64)
        dur_pos = duration_us > 0.0
        np.divide(tot_bytes, duration_sec, out=flow_bytes_per_s, where=dur_pos)

        flow_pkts_per_s = np.zeros(n, dtype=np.float64)
        np.divide(tot_pkts, duration_sec, out=flow_pkts_per_s, where=dur_pos)

        fwd_pkt_len_mean = np.zeros(n, dtype=np.float64)
        fwd_pos = fwd_pkts > 0.0
        np.divide(fwd_bytes, fwd_pkts, out=fwd_pkt_len_mean, where=fwd_pos)

        bwd_pkt_len_mean = np.zeros(n, dtype=np.float64)
        bwd_pos = bwd_pkts > 0.0
        np.divide(bwd_bytes, bwd_pkts, out=bwd_pkt_len_mean, where=bwd_pos)

        flow_iat_mean_us = np.zeros(n, dtype=np.float64)
        iat_valid = tot_pkts >= 2.0
        np.divide(duration_us, tot_pkts - 1.0, out=flow_iat_mean_us, where=iat_valid)

    out64[:, 0] = duration_us
    out64[:, 1] = fwd_pkts
    out64[:, 2] = bwd_pkts
    out64[:, 3] = fwd_bytes
    out64[:, 4] = bwd_bytes
    out64[:, 5] = flow_bytes_per_s
    out64[:, 6] = flow_pkts_per_s
    out64[:, 7] = fwd_pkt_len_mean
    out64[:, 8] = bwd_pkt_len_mean
    out64[:, 9] = flow_iat_mean_us
    out64[:, 10] = syn_cnt
    out64[:, 11] = rst_cnt

    with np.errstate(over="ignore", invalid="ignore"):
        out32 = out64.astype(np.float32)

    out32[out32 == 0.0] = np.float32(0.0)
    if raise_on_nonfinite and not np.all(np.isfinite(out32)):
        raise ValueError("Derived float32 features contain non-finite values (overflow).")
    return out32


def derive_features(
    data: Any = _UNSET,
    fwd_pkts: Any = _UNSET,
    bwd_pkts: Any = _UNSET,
    fwd_bytes: Any = _UNSET,
    bwd_bytes: Any = _UNSET,
    syn_cnt: Any = _UNSET,
    rst_cnt: Any = _UNSET,
    *,
    duration_us: Any = _UNSET,
) -> np.ndarray:
    """Derive the 12 ordered float32 model features from the 7 base flow fields.

    Supported call signatures:
      1. derive_features(mapping_or_series) -> shape (12,), dtype np.float32
      2. derive_features(duration_us, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes, syn_cnt, rst_cnt)
         (positional or keyword) -> shape (12,), dtype np.float32
      3. derive_features(df) -> shape (len(df), 12), dtype np.float32
    """
    if isinstance(data, pd.DataFrame):
        if any(
            arg is not _UNSET
            for arg in (duration_us, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes, syn_cnt, rst_cnt)
        ):
            raise ValueError("Extra scalar arguments cannot be combined with a DataFrame.")
        missing = [field for field in BASE_FIELDS if field not in data.columns]
        if missing:
            raise ValueError(f"DataFrame missing required BASE_FIELDS columns: {missing}")
        arrays = [_series_to_float64_array(data[field], field) for field in BASE_FIELDS]
        if len(data) == 0:
            return np.empty((0, len(FEATURE_ORDER)), dtype=np.float32)
        return _compute_features_arrays(*arrays, raise_on_nonfinite=True)

    if isinstance(data, (Mapping, pd.Series)):
        if any(
            arg is not _UNSET
            for arg in (duration_us, fwd_pkts, bwd_pkts, fwd_bytes, bwd_bytes, syn_cnt, rst_cnt)
        ):
            raise ValueError("Extra scalar arguments cannot be combined with a Mapping or Series.")
        missing = [field for field in BASE_FIELDS if field not in data]
        if missing:
            raise ValueError(f"Input mapping/Series missing required BASE_FIELDS keys: {missing}")
        scalars = [_to_float64_scalar(data[field], field) for field in BASE_FIELDS]
        arrs = [np.array([v], dtype=np.float64) for v in scalars]
        return _compute_features_arrays(*arrs, raise_on_nonfinite=True)[0]

    if data is not _UNSET and duration_us is not _UNSET:
        raise ValueError("Received both positional first argument and keyword 'duration_us'.")

    dur_val = duration_us if duration_us is not _UNSET else data
    scalar_inputs = {
        "duration_us": dur_val,
        "fwd_pkts": fwd_pkts,
        "bwd_pkts": bwd_pkts,
        "fwd_bytes": fwd_bytes,
        "bwd_bytes": bwd_bytes,
        "syn_cnt": syn_cnt,
        "rst_cnt": rst_cnt,
    }
    missing_scalars = [k for k, v in scalar_inputs.items() if v is _UNSET]
    if missing_scalars:
        raise ValueError(f"Missing required base field arguments: {missing_scalars}")

    scalars = [_to_float64_scalar(scalar_inputs[field], field) for field in BASE_FIELDS]
    arrs = [np.array([v], dtype=np.float64) for v in scalars]
    return _compute_features_arrays(*arrs, raise_on_nonfinite=True)[0]


def _normalize_dtype_name(dtype_val: Any, label: str) -> str:
    if dtype_val is None or isinstance(dtype_val, bool):
        raise ValueError(f"{label} must be a valid numpy dtype, got {dtype_val!r}.")
    try:
        return np.dtype(dtype_val).name
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} {dtype_val!r}: {exc}") from exc


def validate_feature_schema(
    expected_features: Any,
    expected_dtype: Any = "float32",
    schema_path: str | Path = "artifacts/feature_schema.json",
) -> dict[str, Any]:
    """Validate expected feature names/order and dtype against persisted schema JSON."""
    if expected_features is None or isinstance(expected_features, (str, bytes, bytearray)):
        raise ValueError(
            "expected_features must be an iterable of feature names (not None/str/bytes)."
        )
    if not isinstance(expected_features, Iterable):
        raise ValueError("expected_features must be an iterable of feature names.")
    expected_list = list(expected_features)
    expected_dtype_name = _normalize_dtype_name(expected_dtype, "expected_dtype")

    schema_file = Path(schema_path)
    with schema_file.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    if not isinstance(schema, dict):
        raise ValueError(f"Schema at {schema_file} must be a JSON object.")

    version = schema.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"Schema version mismatch: expected 1, got {version!r}.")

    schema_features = schema.get("feature_order")
    if not isinstance(schema_features, list):
        raise ValueError(
            f"Schema 'feature_order' must be a list, got {type(schema_features).__name__}."
        )
    if expected_list != schema_features:
        raise ValueError(
            f"Feature order mismatch: expected {expected_list!r}, schema has {schema_features!r}."
        )

    schema_dtype_name = _normalize_dtype_name(schema.get("dtype"), "schema dtype")
    if expected_dtype_name != schema_dtype_name:
        raise ValueError(
            f"Feature dtype mismatch: expected {expected_dtype_name!r}, schema has {schema_dtype_name!r}."
        )

    return schema


def normalize_protocol(val: Any) -> str | None:
    """Normalize IPv4 protocol values to 'TCP', 'UDP', or None."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (list, dict, set, tuple)):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        return None

    if isinstance(val, (int, np.integer)):
        if int(val) == 6:
            return "TCP"
        if int(val) == 17:
            return "UDP"
        return None

    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return None
        if fval == 6.0:
            return "TCP"
        if fval == 17.0:
            return "UDP"
        return None

    if isinstance(val, str):
        s = val.strip().upper()
        if s in {"6", "6.0", "TCP"}:
            return "TCP"
        if s in {"17", "17.0", "UDP"}:
            return "UDP"
        return None

    return None


def map_labels(raw_labels: pd.Series | Iterable[Any], labels_config: Mapping[str, Any]) -> pd.Series:
    """Map raw CSV labels to normalized classes using labels_config['mapping']."""
    if not isinstance(raw_labels, pd.Series):
        series = pd.Series(list(raw_labels), dtype=object)
    else:
        series = raw_labels

    mapping = labels_config["mapping"]
    if len(series) == 0:
        return pd.Series([], dtype=object, index=series.index)

    if series.isna().any():
        raise ValueError("Unmapped or missing (NaN/None) label encountered in raw_labels.")

    unique_labels = pd.unique(series)
    unmapped = [lbl for lbl in unique_labels if lbl not in mapping]
    if unmapped:
        raise ValueError(f"Unmapped label(s) encountered: {unmapped!r}")

    return series.map(mapping)


def _is_valid_ipv4(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return False
    try:
        ipaddress.IPv4Address(s)
        return True
    except ValueError:
        return False


def _fast_ipv4_mask(series: pd.Series) -> np.ndarray:
    na_mask = series.isna().to_numpy()
    out = np.zeros(len(series), dtype=bool)
    non_na_idx = np.flatnonzero(~na_mask)
    if len(non_na_idx) == 0:
        return out
    non_na_vals = series.iloc[non_na_idx]
    cache: dict[tuple[type, Any], bool] = {}
    res = np.empty(len(non_na_idx), dtype=bool)
    for i, val in enumerate(non_na_vals):
        key = (type(val), val) if isinstance(val, (str, int, float, bool, np.generic)) else None
        if key is not None and key in cache:
            res[i] = cache[key]
        else:
            ok = _is_valid_ipv4(val)
            if key is not None:
                cache[key] = ok
            res[i] = ok
    out[non_na_idx] = res
    return out


def _fast_protocol_series(series: pd.Series) -> pd.Series:
    na_mask = series.isna().to_numpy()
    out = np.empty(len(series), dtype=object)
    out[:] = None
    non_na_idx = np.flatnonzero(~na_mask)
    if len(non_na_idx) > 0:
        non_na_vals = series.iloc[non_na_idx]
        cache: dict[tuple[type, Any], str | None] = {}
        mapped = np.empty(len(non_na_idx), dtype=object)
        for i, val in enumerate(non_na_vals):
            key = (type(val), val) if isinstance(val, (str, int, float, bool, np.generic)) else None
            if key is not None and key in cache:
                mapped[i] = cache[key]
            else:
                norm = normalize_protocol(val)
                if key is not None:
                    cache[key] = norm
                mapped[i] = norm
        out[non_na_idx] = mapped
    return pd.Series(out, index=series.index, dtype=object)


def _class_counts(labels: pd.Series, classes: tuple[str, ...] = VALID_CLASSES) -> dict[str, int]:
    vc = labels.value_counts().to_dict()
    return {cls: int(vc.get(cls, 0)) for cls in classes}


def _distinct_vector_counts_per_class(
    labels: pd.Series,
    feat_ids: np.ndarray,
    classes: tuple[str, ...] = VALID_CLASSES,
) -> dict[str, int]:
    if len(labels) == 0:
        return {cls: 0 for cls in classes}
    helper = pd.DataFrame({"_fid": feat_ids, "_y": labels.to_numpy()})
    vc = helper.drop_duplicates().groupby("_y")["_fid"].nunique().to_dict()
    return {cls: int(vc.get(cls, 0)) for cls in classes}


def _resolve_path(path_str: str | Path, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def _infer_project_root(config_path: Path, project_root: str | Path | None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return resolved.parent


def _parse_base_fields_mask_and_arrays(
    df: pd.DataFrame, base_csv_cols: dict[str, str]
) -> tuple[np.ndarray, list[np.ndarray]]:
    n = len(df)
    valid_mask = np.ones(n, dtype=bool)
    parsed_arrays: list[np.ndarray] = []

    for field in BASE_FIELDS:
        col = base_csv_cols[field]
        s = df[col]
        if pd.api.types.is_bool_dtype(s.dtype):
            valid_mask[:] = False
            parsed_arrays.append(np.full(n, np.nan, dtype=np.float64))
            continue

        if pd.api.types.is_object_dtype(s.dtype):
            is_bool_elem = np.fromiter(
                (isinstance(v, (bool, np.bool_)) for v in s), dtype=bool, count=n
            )
            num_series = pd.to_numeric(s, errors="coerce")
            arr = num_series.to_numpy(dtype=np.float64, na_value=np.nan)
            field_valid = (~is_bool_elem) & np.isfinite(arr) & (arr >= 0.0)
        else:
            if isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
                arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                num_series = pd.to_numeric(s, errors="coerce")
                arr = num_series.to_numpy(dtype=np.float64, na_value=np.nan)
            field_valid = np.isfinite(arr) & (arr >= 0.0)

        valid_mask &= field_valid
        parsed_arrays.append(arr)

    return valid_mask, parsed_arrays


def _features_byte_view(features_f32: np.ndarray) -> np.ndarray:
    contig = np.ascontiguousarray(features_f32, dtype=np.float32)
    return contig.view(np.dtype((np.void, contig.shape[1] * 4))).ravel()


def resolve_conflicts(
    labels: pd.Series | Iterable[str],
    feat_ids: np.ndarray,
    majority_threshold: float = 0.95,
    classes: tuple[str, ...] = VALID_CLASSES,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolve conflicting 12-feature vectors using the >= 95% majority label rule.

    - Distinct vectors per class before conflict resolution: vectors with >= 1 row of that class.
    - For vectors with > 1 distinct mapped label:
      * If dominant label share >= majority_threshold: keep vector with dominant label
        (keeping matching rows, dropping minority conflicting rows).
      * Otherwise (< majority_threshold): drop all rows of that vector.
    """
    if not isinstance(labels, pd.Series):
        label_series = pd.Series(list(labels), dtype=object)
    else:
        label_series = labels.reset_index(drop=True)

    fids_arr = np.asarray(feat_ids)
    if len(label_series) != len(fids_arr):
        raise ValueError("labels and feat_ids must have identical length.")

    n = len(label_series)
    if n == 0:
        empty_counts = {cls: 0 for cls in classes}
        empty_loss = {
            cls: {
                "distinct_vectors_before": 0,
                "distinct_vectors_after": 0,
                "distinct_vectors_lost": 0,
                "distinct_vector_loss_ratio": 0.0,
            }
            for cls in classes
        }
        return np.zeros(0, dtype=bool), {
            "majority_threshold": majority_threshold,
            "total_conflicting_vectors": 0,
            "resolved": {
                "vectors_total": 0,
                "vectors_by_kept_class": dict(empty_counts),
                "kept_rows_total": 0,
                "kept_rows_per_class": dict(empty_counts),
                "dropped_minority_rows_total": 0,
                "dropped_minority_rows_per_class": dict(empty_counts),
            },
            "dropped": {
                "vectors_total": 0,
                "vectors_with_class_present": dict(empty_counts),
                "dropped_rows_total": 0,
                "dropped_rows_per_class": dict(empty_counts),
            },
            "distinct_vectors_before_per_class": dict(empty_counts),
            "distinct_vectors_after_per_class": dict(empty_counts),
            "distinct_vector_loss_per_class": empty_loss,
        }

    distinct_before = _distinct_vector_counts_per_class(label_series, fids_arr, classes)

    helper = pd.DataFrame({"_fid": fids_arr, "_y": label_series.to_numpy()})
    fid_nuniq = helper.groupby("_fid", sort=False)["_y"].nunique()
    conflict_fids = fid_nuniq[fid_nuniq > 1].index

    keep_mask = np.ones(n, dtype=bool)
    resolved_vectors_by_class = {cls: 0 for cls in classes}
    resolved_kept_rows_per_class = {cls: 0 for cls in classes}
    resolved_dropped_min_rows_per_class = {cls: 0 for cls in classes}
    dropped_vectors_with_class = {cls: 0 for cls in classes}
    dropped_rows_per_class = {cls: 0 for cls in classes}

    n_resolved_vectors = 0
    n_dropped_vectors = 0

    if len(conflict_fids) > 0:
        in_conflict = helper["_fid"].isin(conflict_fids).to_numpy()
        conf_sub = helper.loc[in_conflict]
        ct = conf_sub.groupby(["_fid", "_y"], sort=False).size().unstack(fill_value=0)

        totals = ct.sum(axis=1)
        max_counts = ct.max(axis=1)
        shares = max_counts / totals
        dom_labels = ct.idxmax(axis=1)

        resolved_mask_fids = shares >= majority_threshold
        resolved_fids = ct.index[resolved_mask_fids]
        dropped_fids = ct.index[~resolved_mask_fids]

        n_resolved_vectors = int(len(resolved_fids))
        n_dropped_vectors = int(len(dropped_fids))

        if n_resolved_vectors > 0:
            res_map = dom_labels.loc[resolved_fids].to_dict()
            for lbl in res_map.values():
                if lbl in resolved_vectors_by_class:
                    resolved_vectors_by_class[lbl] += 1

            is_res_row = helper["_fid"].isin(resolved_fids).to_numpy()
            mapped_dom = helper.loc[is_res_row, "_fid"].map(res_map).to_numpy()
            row_y = helper.loc[is_res_row, "_y"].to_numpy()
            match_dom = row_y == mapped_dom

            res_idx = np.flatnonzero(is_res_row)
            drop_min_idx = res_idx[~match_dom]
            keep_mask[drop_min_idx] = False

            resolved_kept_rows_per_class = _class_counts(
                pd.Series(row_y[match_dom], dtype=object), classes
            )
            resolved_dropped_min_rows_per_class = _class_counts(
                pd.Series(row_y[~match_dom], dtype=object), classes
            )

        if n_dropped_vectors > 0:
            is_drop_row = helper["_fid"].isin(dropped_fids).to_numpy()
            keep_mask[is_drop_row] = False
            dropped_rows_per_class = _class_counts(
                label_series.loc[is_drop_row], classes
            )
            drop_ct = ct.loc[dropped_fids]
            for cls in classes:
                if cls in drop_ct.columns:
                    dropped_vectors_with_class[cls] = int((drop_ct[cls] > 0).sum())

    distinct_after = _distinct_vector_counts_per_class(
        label_series.loc[keep_mask], fids_arr[keep_mask], classes
    )

    distinct_vector_loss: dict[str, dict[str, Any]] = {}
    for cls in classes:
        before_c = distinct_before[cls]
        after_c = distinct_after[cls]
        lost_c = before_c - after_c
        ratio_c = (lost_c / before_c) if before_c > 0 else 0.0
        distinct_vector_loss[cls] = {
            "distinct_vectors_before": before_c,
            "distinct_vectors_after": after_c,
            "distinct_vectors_lost": lost_c,
            "distinct_vector_loss_ratio": round(ratio_c, 6),
        }

    stats = {
        "majority_threshold": majority_threshold,
        "total_conflicting_vectors": int(len(conflict_fids)),
        "resolved": {
            "vectors_total": n_resolved_vectors,
            "vectors_by_kept_class": resolved_vectors_by_class,
            "kept_rows_total": int(sum(resolved_kept_rows_per_class.values())),
            "kept_rows_per_class": resolved_kept_rows_per_class,
            "dropped_minority_rows_total": int(sum(resolved_dropped_min_rows_per_class.values())),
            "dropped_minority_rows_per_class": resolved_dropped_min_rows_per_class,
        },
        "dropped": {
            "vectors_total": n_dropped_vectors,
            "vectors_with_class_present": dropped_vectors_with_class,
            "dropped_rows_total": int(sum(dropped_rows_per_class.values())),
            "dropped_rows_per_class": dropped_rows_per_class,
        },
        "distinct_vectors_before_per_class": distinct_before,
        "distinct_vectors_after_per_class": distinct_after,
        "distinct_vector_loss_per_class": distinct_vector_loss,
    }
    return keep_mask, stats


def find_port_spread_window(
    df: pd.DataFrame,
    src_ip_col: str = "Src IP",
    dst_ip_col: str = "Dst IP",
    dst_port_col: str = "Dst Port",
    ts_col: str = "Timestamp",
    window_sec: float = 10.0,
    port_threshold: int = 50,
) -> dict[str, Any] | None:
    """Find a chronological <= window_sec window where one src_ip contacts > port_threshold distinct dst_ports on one dst_ip."""
    if len(df) == 0:
        return None

    work = df.copy()
    work["_orig_idx"] = df.index
    work["_ts"] = pd.to_datetime(work[ts_col], format="mixed")
    sort_cols = ["_ts", "row_id"] if "row_id" in work.columns else ["_ts", "_orig_idx"]
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    window_ns = int(round(window_sec * 1_000_000_000))

    for (src_ip, dst_ip), grp in work.groupby([src_ip_col, dst_ip_col], sort=False):
        if grp[dst_port_col].nunique() <= port_threshold:
            continue
        ts_ns = grp["_ts"].astype("int64").to_numpy()
        ports = grp[dst_port_col].to_numpy()
        orig_indices = grp["_orig_idx"].to_numpy()

        q: deque[tuple[int, Any, Any]] = deque()
        port_counts: Counter[Any] = Counter()

        for i in range(len(grp)):
            t = int(ts_ns[i])
            p = ports[i]
            oidx = orig_indices[i]
            q.append((t, p, oidx))
            port_counts[p] += 1

            while q and (t - q[0][0] > window_ns):
                _, old_p, _ = q.popleft()
                port_counts[old_p] -= 1
                if port_counts[old_p] == 0:
                    del port_counts[old_p]

            if len(port_counts) > port_threshold:
                t_start_ns = q[0][0]
                t_end_ns = t
                in_full_10s = grp[
                    (grp["_ts"].astype("int64") >= t_start_ns)
                    & (grp["_ts"].astype("int64") <= t_start_ns + window_ns)
                ]
                if len(in_full_10s) <= 250:
                    win_indices = in_full_10s["_orig_idx"].tolist()
                    actual_end_ns = int(in_full_10s["_ts"].astype("int64").max())
                    distinct_ports = int(in_full_10s[dst_port_col].nunique())
                else:
                    win_indices = [item[2] for item in q]
                    actual_end_ns = t_end_ns
                    distinct_ports = len(port_counts)

                return {
                    "src_ip": str(src_ip),
                    "dst_ip": str(dst_ip),
                    "t_start": pd.Timestamp(t_start_ns).isoformat(),
                    "t_end": pd.Timestamp(actual_end_ns).isoformat(),
                    "span_sec": round((actual_end_ns - t_start_ns) / 1e9, 6),
                    "distinct_dst_ports": distinct_ports,
                    "pair_window_rows": len(win_indices),
                    "window_orig_indices": win_indices,
                }

    return None


def _sample_fixture_stratified(
    pool_df: pd.DataFrame,
    target_size: int,
    random_state: int,
    min_per_class: int = 10,
) -> pd.DataFrame:
    if target_size <= 0 or len(pool_df) == 0:
        return pool_df.iloc[:0].copy()
    if target_size >= len(pool_df):
        return pool_df.copy()

    vc = pool_df["mapped_label"].value_counts().to_dict()
    present_classes = [c for c in VALID_CLASSES if vc.get(c, 0) > 0]

    raw_guaranteed = {c: min(min_per_class, int(vc[c])) for c in present_classes}
    total_guaranteed = sum(raw_guaranteed.values())
    if total_guaranteed > target_size:
        quotas = {c: int(target_size * vc[c] / len(pool_df)) for c in present_classes}
        rem = target_size - sum(quotas.values())
        by_rem = sorted(
            present_classes,
            key=lambda c: (-(target_size * vc[c] / len(pool_df) - quotas[c]), VALID_CLASSES.index(c)),
        )
        for c in by_rem:
            if rem == 0:
                break
            if quotas[c] < vc[c]:
                quotas[c] += 1
                rem -= 1
        raw_guaranteed = quotas

    guaranteed_parts = []
    for idx_c, c in enumerate(present_classes):
        n_take = raw_guaranteed[c]
        if n_take > 0:
            cls_df = pool_df[pool_df["mapped_label"] == c]
            guaranteed_parts.append(cls_df.sample(n=n_take, random_state=random_state + idx_c))
    guaranteed_df = pd.concat(guaranteed_parts, axis=0) if guaranteed_parts else pool_df.iloc[:0]

    remaining_quota = target_size - len(guaranteed_df)
    if remaining_quota <= 0:
        return guaranteed_df

    rem_pool = pool_df.drop(index=guaranteed_df.index)
    rem_vc = rem_pool["mapped_label"].value_counts().to_dict()
    rem_classes = [c for c in VALID_CLASSES if rem_vc.get(c, 0) > 0]
    rem_total = len(rem_pool)

    exact = {c: remaining_quota * rem_vc[c] / rem_total for c in rem_classes}
    alloc = {c: min(int(math.floor(exact[c])), int(rem_vc[c])) for c in rem_classes}
    rem = remaining_quota - sum(alloc.values())
    by_frac = sorted(
        rem_classes,
        key=lambda c: (-(exact[c] - alloc[c]), VALID_CLASSES.index(c)),
    )
    for c in by_frac:
        if rem == 0:
            break
        if alloc[c] < rem_vc[c]:
            alloc[c] += 1
            rem -= 1

    extra_parts = []
    for idx_c, c in enumerate(rem_classes):
        n_take = alloc[c]
        if n_take > 0:
            cls_pool = rem_pool[rem_pool["mapped_label"] == c]
            extra_parts.append(cls_pool.sample(n=n_take, random_state=random_state + 100 + idx_c))

    if extra_parts:
        return pd.concat([guaranteed_df, *extra_parts], axis=0)
    return guaranteed_df


def run_pipeline(
    config_path: str | Path = "configs/config.yaml",
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic ingestion, filtering, feature derivation, >=95% conflict resolution, deduplication, splitting, and fixture build."""
    cfg_path = Path(config_path)
    root = _infer_project_root(cfg_path, project_root)
    resolved_cfg_path = cfg_path if cfg_path.is_absolute() else (root / cfg_path)

    with resolved_cfg_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    paths_cfg = config["paths"]
    data_cfg = config["data"]
    features_cfg = config["features"]

    columns_path = _resolve_path(paths_cfg["columns_config"], root)
    labels_path = _resolve_path(paths_cfg["labels_config"], root)
    raw_data_dir = _resolve_path(paths_cfg["raw_data_dir"], root)
    splits_dir = _resolve_path(paths_cfg["splits_dir"], root)
    processed_dir = _resolve_path(paths_cfg["processed_dir"], root)
    feature_schema_path = _resolve_path(paths_cfg["feature_schema"], root)
    data_summary_path = _resolve_path(paths_cfg["data_summary"], root)
    sample_replay_path = _resolve_path(paths_cfg["sample_replay"], root)

    with columns_path.open("r", encoding="utf-8") as f:
        columns_cfg = yaml.safe_load(f)
    with labels_path.open("r", encoding="utf-8") as f:
        labels_cfg = yaml.safe_load(f)

    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")
    csv_files = sorted(raw_data_dir.glob("*.csv"), key=lambda p: p.name)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {raw_data_dir}")

    base_csv_map: dict[str, str] = columns_cfg["base_fields"]
    meta_csv_map: dict[str, str] = columns_cfg["metadata"]
    label_col: str = columns_cfg["label_column"]

    base_csv_cols = [base_csv_map[field] for field in BASE_FIELDS]
    meta_csv_cols = list(meta_csv_map.values())
    required_cols = [*meta_csv_cols, *base_csv_cols, label_col]

    raw_frames: list[pd.DataFrame] = []
    raw_rows_per_csv: dict[str, int] = {}
    for csv_path in csv_files:
        header_cols = list(pd.read_csv(csv_path, nrows=0).columns)
        missing_cols = [c for c in required_cols if c not in header_cols]
        if missing_cols:
            raise ValueError(f"CSV {csv_path.name} missing required columns: {missing_cols}")

        df_part = pd.read_csv(csv_path, usecols=required_cols, low_memory=False)
        n_part = len(df_part)
        raw_rows_per_csv[csv_path.name] = n_part
        df_part["row_id"] = [f"{csv_path.name}:{idx}" for idx in range(n_part)]
        raw_frames.append(df_part)

    df = pd.concat(raw_frames, axis=0, ignore_index=True)
    del raw_frames
    total_raw_rows = len(df)
    raw_label_counts = {str(k): int(v) for k, v in df[label_col].value_counts(dropna=False).items()}

    df["raw_label"] = df[label_col]
    df["mapped_label"] = map_labels(df["raw_label"], labels_cfg)

    excl_label = labels_cfg.get("exclude_label", INSUFFICIENT_SUPPORT_LABEL)
    initial_mapped_vc = df["mapped_label"].value_counts().to_dict()
    initial_mapped_counts = {
        cls: int(initial_mapped_vc.get(cls, 0)) for cls in (*VALID_CLASSES, excl_label)
    }

    excl_mask = df["mapped_label"] == excl_label
    excl_raw_vc = df.loc[excl_mask, "raw_label"].value_counts().to_dict()
    insufficient_support_summary = {
        "total": int(excl_mask.sum()),
        "by_raw_label": {str(k): int(v) for k, v in excl_raw_vc.items()},
    }

    df = df.loc[~excl_mask].reset_index(drop=True)
    step1_row_counts = _class_counts(df["mapped_label"])
    print(
        f"[Step 1 - Post Label Mapping] rows={len(df)} "
        f"(excluded insufficient_support={insufficient_support_summary['total']}): "
        f"rows_per_class={step1_row_counts} | distinct_vectors=N/A (pre-feature-derivation)"
    )

    allowed_protocols_norm = {
        norm
        for norm in (normalize_protocol(p) for p in data_cfg["allowed_protocols"])
        if norm is not None
    }
    proto_col = meta_csv_map["protocol"]
    src_ip_col = meta_csv_map["src_ip"]
    dst_ip_col = meta_csv_map["dst_ip"]
    dst_port_col = meta_csv_map["dst_port"]
    ts_col = meta_csv_map["timestamp"]

    norm_proto = _fast_protocol_series(df[proto_col])
    proto_keep_mask = norm_proto.isin(allowed_protocols_norm).to_numpy()
    non_tcp_udp_drops = int((~proto_keep_mask).sum())

    df = df.loc[proto_keep_mask].reset_index(drop=True)
    df[proto_col] = norm_proto.loc[proto_keep_mask].reset_index(drop=True)

    src_ipv4_ok = _fast_ipv4_mask(df[src_ip_col])
    dst_ipv4_ok = _fast_ipv4_mask(df[dst_ip_col])
    ipv4_keep_mask = src_ipv4_ok & dst_ipv4_ok
    non_ipv4_drops = int((~ipv4_keep_mask).sum())

    df = df.loc[ipv4_keep_mask].reset_index(drop=True)
    step2_total_drops = non_tcp_udp_drops + non_ipv4_drops
    step2_row_counts = _class_counts(df["mapped_label"])
    print(
        f"[Step 2 - Post IPv4 + TCP/UDP Filter] rows={len(df)} "
        f"(dropped non_tcp_udp={non_tcp_udp_drops}, non_ipv4={non_ipv4_drops}): "
        f"rows_per_class={step2_row_counts} | distinct_vectors=N/A (pre-feature-derivation)"
    )

    base_valid_mask, parsed_base_arrays = _parse_base_fields_mask_and_arrays(df, base_csv_map)
    invalid_base_drops = int((~base_valid_mask).sum())

    df = df.loc[base_valid_mask].reset_index(drop=True)
    valid_base_arrays = [arr[base_valid_mask] for arr in parsed_base_arrays]

    features_f32 = _compute_features_arrays(*valid_base_arrays, raise_on_nonfinite=False)
    finite_f32_mask = np.all(np.isfinite(features_f32), axis=1)
    overflow_drops = int((~finite_f32_mask).sum())

    if overflow_drops > 0:
        df = df.loc[finite_f32_mask].reset_index(drop=True)
        features_f32 = features_f32[finite_f32_mask]
        valid_base_arrays = [arr[finite_f32_mask] for arr in valid_base_arrays]

    for field, arr in zip(BASE_FIELDS, valid_base_arrays):
        df[base_csv_map[field]] = arr

    feat_bytes = _features_byte_view(features_f32)
    _, feat_ids = np.unique(feat_bytes, return_inverse=True)

    step3_total_drops = invalid_base_drops + overflow_drops
    step3_row_counts = _class_counts(df["mapped_label"])
    step3_distinct_vectors = _distinct_vector_counts_per_class(df["mapped_label"], feat_ids)
    step3_total_distinct_vectors = int(len(np.unique(feat_ids)))

    print(
        f"[Step 3 - Post Invalid Base Fields & Overflow Drop] rows={len(df)} "
        f"(dropped invalid_base={invalid_base_drops}, float32_overflow={overflow_drops}), "
        f"distinct_vectors={step3_total_distinct_vectors}: "
        f"rows_per_class={step3_row_counts} | distinct_vectors_per_class={step3_distinct_vectors}"
    )

    df_step3 = df.copy()
    df_step3["_fid"] = feat_ids

    majority_threshold = float(data_cfg.get("conflict_majority_threshold", 0.95))
    max_dv_loss_ratio = float(
        data_cfg.get(
            "max_distinct_vector_loss_ratio",
            data_cfg.get("max_class_loss_ratio", 0.50),
        )
    )

    keep_step4, conflict_stats = resolve_conflicts(
        df["mapped_label"],
        feat_ids,
        majority_threshold=majority_threshold,
        classes=VALID_CLASSES,
    )

    df_step4 = df.loc[keep_step4].reset_index(drop=True)
    features_step4 = features_f32[keep_step4]
    fids_step4 = feat_ids[keep_step4]

    step4_row_counts = _class_counts(df_step4["mapped_label"])
    step4_distinct_vectors = conflict_stats["distinct_vectors_after_per_class"]
    step4_total_distinct_vectors = int(len(np.unique(fids_step4)))

    print(
        f"[Step 4 - Post Conflict Resolution (>= {majority_threshold:.0%} rule)] rows={len(df_step4)}, "
        f"distinct_vectors={step4_total_distinct_vectors} | "
        f"conflicting_vectors={conflict_stats['total_conflicting_vectors']} "
        f"(resolved={conflict_stats['resolved']['vectors_total']}, "
        f"dropped={conflict_stats['dropped']['vectors_total']})"
    )
    print(
        f"  Resolved (>=95%): kept_rows={conflict_stats['resolved']['kept_rows_total']} "
        f"{conflict_stats['resolved']['kept_rows_per_class']} | "
        f"dropped_minority_rows={conflict_stats['resolved']['dropped_minority_rows_total']} "
        f"{conflict_stats['resolved']['dropped_minority_rows_per_class']}"
    )
    print(
        f"  Dropped (<95%): vectors={conflict_stats['dropped']['vectors_total']} "
        f"(with_class={conflict_stats['dropped']['vectors_with_class_present']}) | "
        f"dropped_rows={conflict_stats['dropped']['dropped_rows_total']} "
        f"{conflict_stats['dropped']['dropped_rows_per_class']}"
    )
    print(f"  rows_per_class={step4_row_counts} | distinct_vectors_per_class={step4_distinct_vectors}")

    print("[Distinct-Vector Conflict Loss Check]")
    violating_classes: list[str] = []
    dv_loss_info = conflict_stats["distinct_vector_loss_per_class"]
    for cls in VALID_CLASSES:
        info = dv_loss_info[cls]
        print(
            f"  {cls}: before={info['distinct_vectors_before']}, "
            f"after={info['distinct_vectors_after']}, "
            f"lost={info['distinct_vectors_lost']}, "
            f"loss_ratio={info['distinct_vector_loss_ratio']:.4%}"
        )
        if info["distinct_vectors_before"] > 0 and info["distinct_vector_loss_ratio"] > max_dv_loss_ratio:
            violating_classes.append(cls)

    if violating_classes:
        stop_reason = (
            f"Distinct-vector conflict loss exceeded {max_dv_loss_ratio:.0%} for: {violating_classes}"
        )
        print("=" * 72)
        print("STOP: Critical distinct-vector loss threshold exceeded (>50%)!")
        print(f"Reason: {stop_reason}")
        print("No split files, artifacts, or sample fixture were written.")
        print("=" * 72)
        return {
            "stopped": True,
            "stop_reason": stop_reason,
            "violating_classes": violating_classes,
            "csv_files": [p.name for p in csv_files],
            "raw_rows_per_csv": raw_rows_per_csv,
            "conflict_resolution": conflict_stats,
            "per_class_row_counts": {
                "step1_post_label_mapping": step1_row_counts,
                "step2_post_protocol_filter": step2_row_counts,
                "step3_post_invalid_drop": step3_row_counts,
                "step4_post_conflict_resolution": step4_row_counts,
            },
            "per_class_distinct_vector_counts": {
                "step3_pre_conflict_resolution": step3_distinct_vectors,
                "step4_post_conflict_resolution": step4_distinct_vectors,
            },
        }

    step5_helper = pd.DataFrame({"_fid": fids_step4})
    counts_per_fid = step5_helper.groupby("_fid", sort=False).size().to_dict()
    is_dup_row = step5_helper.duplicated(subset=["_fid"], keep="first").to_numpy()
    dup_dropped_per_class = _class_counts(df_step4.loc[is_dup_row, "mapped_label"])
    dup_dropped_total = int(is_dup_row.sum())

    keep_step5 = ~is_dup_row
    df_dedup = df_step4.loc[keep_step5].reset_index(drop=True)
    features_dedup = features_step4[keep_step5]
    fids_dedup = fids_step4[keep_step5]
    df_dedup["_fid"] = fids_dedup
    df_dedup["original_row_count"] = [int(counts_per_fid[int(fid)]) for fid in fids_dedup]

    for idx, feat_name in enumerate(FEATURE_ORDER):
        df_dedup[feat_name] = features_dedup[:, idx]

    step5_row_counts = _class_counts(df_dedup["mapped_label"])
    step5_distinct_vectors = _distinct_vector_counts_per_class(df_dedup["mapped_label"], fids_dedup)
    assert step5_row_counts == step5_distinct_vectors, "Post-dedup row counts must equal distinct vector counts!"
    print(
        f"[Step 5 - Post Deduplication] rows={len(df_dedup)}, distinct_vectors={len(df_dedup)}, "
        f"sum(original_row_count)={int(df_dedup['original_row_count'].sum())} "
        f"(dropped_duplicate_rows={dup_dropped_total}): "
        f"rows_per_class={step5_row_counts} | distinct_vectors_per_class={step5_distinct_vectors}"
    )

    random_state = int(data_cfg["random_state"])
    split_ratios = data_cfg["split_ratios"]
    val_ratio = float(split_ratios["val"])
    test_ratio = float(split_ratios["test"])
    temp_size = val_ratio + test_ratio
    test_in_temp = test_ratio / temp_size

    train_df, temp_df = train_test_split(
        df_dedup,
        test_size=temp_size,
        stratify=df_dedup["mapped_label"],
        random_state=random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_in_temp,
        stratify=temp_df["mapped_label"],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_counts = _class_counts(train_df["mapped_label"])
    val_counts = _class_counts(val_df["mapped_label"])
    test_counts = _class_counts(test_df["mapped_label"])
    train_weighted_counts = {
        cls: int(train_df.loc[train_df["mapped_label"] == cls, "original_row_count"].sum())
        for cls in VALID_CLASSES
    }
    val_weighted_counts = {
        cls: int(val_df.loc[val_df["mapped_label"] == cls, "original_row_count"].sum())
        for cls in VALID_CLASSES
    }
    test_weighted_counts = {
        cls: int(test_df.loc[test_df["mapped_label"] == cls, "original_row_count"].sum())
        for cls in VALID_CLASSES
    }

    print(
        f"[Step 6 - Split train] vectors={len(train_df)}, "
        f"sum(original_row_count)={int(train_df['original_row_count'].sum())}: {train_counts}"
    )
    print(
        f"[Step 6 - Split val]   vectors={len(val_df)}, "
        f"sum(original_row_count)={int(val_df['original_row_count'].sum())}: {val_counts}"
    )
    print(
        f"[Step 6 - Split test]  vectors={len(test_df)}, "
        f"sum(original_row_count)={int(test_df['original_row_count'].sum())}: {test_counts}"
    )

    train_ids = set(train_df["row_id"])
    val_ids = set(val_df["row_id"])
    test_ids = set(test_df["row_id"])

    assert len(train_ids & val_ids) == 0, "Shared row_id between train and val!"
    assert len(train_ids & test_ids) == 0, "Shared row_id between train and test!"
    assert len(val_ids & test_ids) == 0, "Shared row_id between val and test!"

    train_fvec = _features_byte_view(train_df[list(FEATURE_ORDER)].to_numpy(dtype=np.float32))
    val_fvec = _features_byte_view(val_df[list(FEATURE_ORDER)].to_numpy(dtype=np.float32))
    test_fvec = _features_byte_view(test_df[list(FEATURE_ORDER)].to_numpy(dtype=np.float32))

    assert len(np.intersect1d(train_fvec, val_fvec)) == 0, "Shared 12-feature vector between train and val!"
    assert len(np.intersect1d(train_fvec, test_fvec)) == 0, "Shared 12-feature vector between train and test!"
    assert len(np.intersect1d(val_fvec, test_fvec)) == 0, "Shared 12-feature vector between val and test!"

    test_fid_to_label = dict(zip(test_df["_fid"].astype(int), test_df["mapped_label"]))
    in_test_fid = df_step3["_fid"].isin(test_fid_to_label.keys()).to_numpy()
    cand_df = df_step3.loc[in_test_fid].copy()
    cand_df = cand_df.loc[
        cand_df["mapped_label"] == cand_df["_fid"].map(test_fid_to_label)
    ].reset_index(drop=True)

    window_sec = float(data_cfg.get("port_spread_window_sec", 10.0))
    port_threshold = int(data_cfg.get("port_spread_threshold", 50))
    win_info = find_port_spread_window(
        cand_df,
        src_ip_col=src_ip_col,
        dst_ip_col=dst_ip_col,
        dst_port_col=dst_port_col,
        ts_col=ts_col,
        window_sec=window_sec,
        port_threshold=port_threshold,
    )

    if win_info is None:
        stop_reason = (
            f"No {window_sec:g}s R2_PORT_SPREAD window (>{port_threshold} distinct Dst Ports "
            f"from one Src IP to one Dst IP) found among original rows whose vector is in test."
        )
        print("=" * 72)
        print("STOP: No R2_PORT_SPREAD window found among test-vector original rows!")
        print(f"Reason: {stop_reason}")
        print("No sample_replay.csv or split/artifact files were written.")
        print("=" * 72)
        return {
            "stopped": True,
            "stop_reason": stop_reason,
            "test_vector_original_rows": len(cand_df),
        }

    win_df = cand_df.loc[win_info["window_orig_indices"]].copy()
    fixture_target = int(data_cfg["fixture_sample_size"])
    rem_quota = max(0, fixture_target - len(win_df))
    rem_pool = cand_df.drop(index=win_df.index)
    sample_extra = _sample_fixture_stratified(
        rem_pool,
        target_size=rem_quota,
        random_state=random_state,
        min_per_class=10,
    )
    fixture_df = pd.concat([win_df, sample_extra], axis=0)
    fixture_df = fixture_df.assign(_sort_ts=pd.to_datetime(fixture_df[ts_col], format="mixed"))
    fixture_df = (
        fixture_df.sort_values(by=["_sort_ts", "row_id"], kind="mergesort")
        .drop(columns=["_sort_ts"])
        .reset_index(drop=True)
    )
    fixture_df[label_col] = fixture_df["raw_label"]
    fixture_cols = ["row_id", *base_csv_cols, *meta_csv_cols, label_col, "mapped_label"]
    fixture_out = fixture_df[fixture_cols]

    fx_base_input = fixture_out[base_csv_cols].rename(
        columns={csv_col: field for field, csv_col in base_csv_map.items()}
    )
    fx_fvec = _features_byte_view(derive_features(fx_base_input))
    train_fvec_set = set(train_fvec.tolist())
    val_fvec_set = set(val_fvec.tolist())
    test_fvec_set = set(test_fvec.tolist())
    test_fvec_to_label = dict(zip(test_fvec.tolist(), test_df["mapped_label"].tolist()))

    fx_in_test = sum(v in test_fvec_set for v in fx_fvec.tolist())
    fx_in_train = sum(v in train_fvec_set for v in fx_fvec.tolist())
    fx_in_val = sum(v in val_fvec_set for v in fx_fvec.tolist())
    fx_label_match = sum(
        test_fvec_to_label.get(v) == lbl
        for v, lbl in zip(fx_fvec.tolist(), fixture_out["mapped_label"].tolist())
    )
    assert fx_in_test == len(fixture_out), f"Fixture has non-test vector rows: {fx_in_test}/{len(fixture_out)}"
    assert fx_in_train == 0 and fx_in_val == 0, "Fixture vector leaked into train or val!"
    assert fx_label_match == len(fixture_out), "Fixture label mismatch vs test split vector label!"

    fx_win_check = find_port_spread_window(
        fixture_out,
        src_ip_col=src_ip_col,
        dst_ip_col=dst_ip_col,
        dst_port_col=dst_port_col,
        ts_col=ts_col,
        window_sec=window_sec,
        port_threshold=port_threshold,
    )
    assert fx_win_check is not None, "Fixture missing R2_PORT_SPREAD 10s window!"

    print(
        f"[Step 9 - Fixture Verified] rows={len(fixture_out)}, "
        f"in_test_vectors={fx_in_test}/{len(fixture_out)}, "
        f"in_train={fx_in_train}, in_val={fx_in_val}, "
        f"R2_PORT_SPREAD_window=({fx_win_check['src_ip']} -> {fx_win_check['dst_ip']}, "
        f"distinct_ports={fx_win_check['distinct_dst_ports']}, span_s={fx_win_check['span_sec']})"
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    feature_schema_path.parent.mkdir(parents=True, exist_ok=True)
    data_summary_path.parent.mkdir(parents=True, exist_ok=True)
    sample_replay_path.parent.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        row_ids_file = splits_dir / f"{split_name}_row_ids.json"
        with row_ids_file.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(split_df["row_id"].tolist(), f)

        row_counts_file = splits_dir / f"{split_name}_original_row_counts.json"
        with row_counts_file.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(
                dict(zip(split_df["row_id"].tolist(), split_df["original_row_count"].astype(int).tolist())),
                f,
            )

    processed_cols = [
        "row_id",
        *meta_csv_cols,
        "raw_label",
        "mapped_label",
        "original_row_count",
        *base_csv_cols,
        *FEATURE_ORDER,
    ]
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_df[processed_cols].to_csv(processed_dir / f"{split_name}.csv", index=False)

    schema_obj = {
        "feature_order": list(FEATURE_ORDER),
        "dtype": str(features_cfg["dtype"]),
        "version": int(features_cfg["schema_version"]),
    }
    assert "original_row_count" not in schema_obj["feature_order"]
    with feature_schema_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(schema_obj, f, indent=2)
        f.write("\n")

    validate_feature_schema(FEATURE_ORDER, features_cfg["dtype"], feature_schema_path)

    fixture_out.to_csv(sample_replay_path, index=False)

    summary = {
        "stopped": False,
        "config": {
            "random_state": random_state,
            "split_ratios": dict(split_ratios),
            "conflict_majority_threshold": majority_threshold,
            "max_distinct_vector_loss_ratio": max_dv_loss_ratio,
            "fixture_sample_size": int(data_cfg["fixture_sample_size"]),
            "port_spread_window_sec": window_sec,
            "port_spread_threshold": port_threshold,
        },
        "csv_files": [p.name for p in csv_files],
        "raw_rows_per_csv": raw_rows_per_csv,
        "total_raw_rows": total_raw_rows,
        "raw_label_counts": raw_label_counts,
        "initial_mapped_counts": initial_mapped_counts,
        "insufficient_support": insufficient_support_summary,
        "drops": {
            "step1_insufficient_support_excluded": insufficient_support_summary["total"],
            "step2_non_tcp_udp": non_tcp_udp_drops,
            "step2_non_ipv4": non_ipv4_drops,
            "step2_total": step2_total_drops,
            "step3_invalid_base_fields": invalid_base_drops,
            "step3_float32_overflow": overflow_drops,
            "step3_total": step3_total_drops,
            "step4_conflict_resolution": conflict_stats,
            "step5_duplicates": {
                "dropped_rows_total": dup_dropped_total,
                "dropped_rows_per_class": dup_dropped_per_class,
            },
        },
        "per_class_row_counts": {
            "step1_post_label_mapping": step1_row_counts,
            "step2_post_protocol_filter": step2_row_counts,
            "step3_post_invalid_drop": step3_row_counts,
            "step4_post_conflict_resolution": step4_row_counts,
            "step5_post_dedup": step5_row_counts,
            "train_vectors": train_counts,
            "val_vectors": val_counts,
            "test_vectors": test_counts,
            "train_weighted_by_original_row_count": train_weighted_counts,
            "val_weighted_by_original_row_count": val_weighted_counts,
            "test_weighted_by_original_row_count": test_weighted_counts,
        },
        "per_class_distinct_vector_counts": {
            "step3_pre_conflict_resolution": step3_distinct_vectors,
            "step4_post_conflict_resolution": step4_distinct_vectors,
            "step5_post_dedup": step5_distinct_vectors,
            "train": train_counts,
            "val": val_counts,
            "test": test_counts,
        },
        "verification": {
            "zero_shared_row_id_train_val": True,
            "zero_shared_row_id_train_test": True,
            "zero_shared_row_id_val_test": True,
            "zero_shared_features_train_val": True,
            "zero_shared_features_train_test": True,
            "zero_shared_features_val_test": True,
            "fixture_rows": len(fixture_out),
            "fixture_100pct_in_test_vectors": True,
            "fixture_0pct_in_train_or_val_vectors": True,
            "fixture_port_spread_window": {
                "src_ip": fx_win_check["src_ip"],
                "dst_ip": fx_win_check["dst_ip"],
                "t_start": fx_win_check["t_start"],
                "t_end": fx_win_check["t_end"],
                "span_sec": fx_win_check["span_sec"],
                "distinct_dst_ports": fx_win_check["distinct_dst_ports"],
                "pair_window_rows": fx_win_check["pair_window_rows"],
            },
            "feature_schema_validated": True,
        },
        "documented_limitations": (
            "Random split puts flows from the same attack session in train and test, "
            "so scores are optimistic."
        ),
    }

    with data_summary_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("[Verification] All leakage, fixture, and feature schema checks PASSED.")
    return summary
