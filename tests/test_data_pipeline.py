# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for feature derivation, schema validation, conflict resolution, splits, and fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import src.data_pipeline as dp

PROJ_ROOT = Path(__file__).resolve().parent.parent


def test_derive_features_known_values_and_dtype() -> None:
    vec = dp.derive_features(2_000_000, 3, 2, 300, 400, 1, 0)
    assert vec.dtype == np.float32
    assert vec.shape == (12,)
    expected = np.array(
        [2_000_000.0, 3.0, 2.0, 300.0, 400.0, 350.0, 2.5, 100.0, 200.0, 500_000.0, 1.0, 0.0],
        dtype=np.float32,
    )
    assert np.array_equal(vec, expected)

    as_dict = {
        "duration_us": 2_000_000,
        "fwd_pkts": 3,
        "bwd_pkts": 2,
        "fwd_bytes": 300,
        "bwd_bytes": 400,
        "syn_cnt": 1,
        "rst_cnt": 0,
    }
    assert np.array_equal(dp.derive_features(as_dict), expected)
    df_out = dp.derive_features(pd.DataFrame([as_dict]))
    assert df_out.dtype == np.float32
    assert df_out.shape == (1, 12)
    assert np.array_equal(df_out[0], expected)


def test_derive_features_edge_cases() -> None:
    z_dur = dp.derive_features(0, 2, 2, 120, 80, 1, 0)
    assert z_dur.dtype == np.float32
    assert z_dur[5] == 0.0
    assert z_dur[6] == 0.0
    assert z_dur[7] == 60.0
    assert z_dur[8] == 40.0
    assert z_dur[9] == 0.0

    one_pkt = dp.derive_features(500_000, 1, 0, 64, 0, 1, 0)
    assert one_pkt.dtype == np.float32
    assert one_pkt[7] == 64.0
    assert one_pkt[8] == 0.0
    assert one_pkt[9] == 0.0

    zero_bwd = dp.derive_features(1_000_000, 5, 0, 500, 0, 1, 0)
    assert zero_bwd.dtype == np.float32
    assert zero_bwd[5] == 500.0
    assert zero_bwd[6] == 5.0
    assert zero_bwd[7] == 100.0
    assert zero_bwd[8] == 0.0
    assert zero_bwd[9] == 250_000.0


def test_derive_features_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        dp.derive_features(-1, 1, 0, 60, 0, 0, 0)
    with pytest.raises(ValueError):
        dp.derive_features(np.nan, 1, 0, 60, 0, 0, 0)
    with pytest.raises(ValueError):
        dp.derive_features(True, 1, 0, 60, 0, 0, 0)
    with pytest.raises(ValueError):
        dp.derive_features(1e-30, 1, 0, 1e30, 0, 0, 0)


def test_feature_schema_validation_and_mismatch_errors(tmp_path: Path) -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    schema = dp.validate_feature_schema(dp.FEATURE_ORDER, "float32", schema_path)
    assert schema["version"] == 1
    assert schema["dtype"] == "float32"
    assert "original_row_count" not in schema["feature_order"]
    assert len(schema["feature_order"]) == 12

    swapped = list(dp.FEATURE_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError):
        dp.validate_feature_schema(swapped, "float32", schema_path)

    with pytest.raises(ValueError):
        dp.validate_feature_schema([*dp.FEATURE_ORDER, "original_row_count"], "float32", schema_path)

    with pytest.raises(ValueError):
        dp.validate_feature_schema(dp.FEATURE_ORDER, "float64", schema_path)

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps({"feature_order": list(dp.FEATURE_ORDER), "dtype": "float32", "version": 2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        dp.validate_feature_schema(dp.FEATURE_ORDER, "float32", bad_schema)


def test_conflict_resolution_95_rule_and_original_row_count() -> None:
    labels = pd.Series(
        (["PORTSCAN"] * 19)
        + ["BENIGN"]
        + (["PORTSCAN"] * 18)
        + (["BENIGN"] * 2)
        + (["BENIGN"] * 3),
        dtype=object,
    )
    fids = np.array(([0] * 20) + ([1] * 20) + ([2] * 3))

    keep_mask, stats = dp.resolve_conflicts(labels, fids, majority_threshold=0.95)
    assert stats["total_conflicting_vectors"] == 2
    assert stats["resolved"]["vectors_total"] == 1
    assert stats["resolved"]["vectors_by_kept_class"]["PORTSCAN"] == 1
    assert stats["resolved"]["kept_rows_total"] == 19
    assert stats["resolved"]["dropped_minority_rows_total"] == 1
    assert stats["resolved"]["dropped_minority_rows_per_class"]["BENIGN"] == 1

    assert stats["dropped"]["vectors_total"] == 1
    assert stats["dropped"]["dropped_rows_total"] == 20
    assert stats["dropped"]["dropped_rows_per_class"]["PORTSCAN"] == 18
    assert stats["dropped"]["dropped_rows_per_class"]["BENIGN"] == 2

    kept_labels = labels.loc[keep_mask].reset_index(drop=True)
    kept_fids = fids[keep_mask]
    assert len(kept_labels) == 22
    assert kept_labels.value_counts().to_dict() == {"PORTSCAN": 19, "BENIGN": 3}

    counts_by_fid = pd.Series(kept_fids).value_counts().to_dict()
    assert counts_by_fid == {0: 19, 2: 3}


def test_pipeline_stops_when_distinct_vector_loss_exceeds_50_percent(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rows = []
    for i, dur in enumerate([100, 100, 200, 200]):
        rows.append(
            {
                "Flow ID": f"f{i}",
                "Src IP": "10.0.0.1",
                "Src Port": 1000 + i,
                "Dst IP": "10.0.0.2",
                "Dst Port": 80,
                "Protocol": 6,
                "Timestamp": f"2017-07-07 12:00:0{i}",
                "Flow Duration": dur,
                "Total Fwd Packet": 1,
                "Total Bwd packets": 1,
                "Total Length of Fwd Packet": 50,
                "Total Length of Bwd Packet": 50,
                "SYN Flag Count": 1,
                "RST Flag Count": 0,
                "Label": "Botnet" if i % 2 == 0 else "BENIGN",
            }
        )
    for j in range(10):
        rows.append(
            {
                "Flow ID": f"b{j}",
                "Src IP": "10.0.0.3",
                "Src Port": 2000 + j,
                "Dst IP": "10.0.0.4",
                "Dst Port": 443,
                "Protocol": 6,
                "Timestamp": f"2017-07-07 12:01:{j:02d}",
                "Flow Duration": 500 + j,
                "Total Fwd Packet": 2,
                "Total Bwd packets": 2,
                "Total Length of Fwd Packet": 100,
                "Total Length of Bwd Packet": 100,
                "SYN Flag Count": 1,
                "RST Flag Count": 0,
                "Label": "BENIGN",
            }
        )
    pd.DataFrame(rows).to_csv(raw_dir / "toy.csv", index=False)

    cfg = {
        "paths": {
            "raw_data_dir": str(raw_dir),
            "splits_dir": str(tmp_path / "splits"),
            "processed_dir": str(tmp_path / "processed"),
            "columns_config": str(PROJ_ROOT / "configs/columns.yaml"),
            "labels_config": str(PROJ_ROOT / "configs/labels.yaml"),
            "feature_schema": str(tmp_path / "feature_schema.json"),
            "data_summary": str(tmp_path / "data_summary.json"),
            "sample_replay": str(tmp_path / "sample_replay.csv"),
        },
        "data": {
            "random_state": 42,
            "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "allowed_protocols": [6, 17, "TCP", "UDP"],
            "conflict_majority_threshold": 0.95,
            "max_distinct_vector_loss_ratio": 0.50,
            "fixture_sample_size": 50,
        },
        "features": {"dtype": "float32", "schema_version": 1},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    res = dp.run_pipeline(cfg_path, project_root=tmp_path)
    assert res["stopped"] is True
    assert "BOTNET" in res["violating_classes"]
    assert not (tmp_path / "splits").exists()
    assert not (tmp_path / "feature_schema.json").exists()
    assert not (tmp_path / "sample_replay.csv").exists()


def test_persisted_splits_non_overlap_and_fixture_integrity() -> None:
    f_dtypes = {col: np.float32 for col in dp.FEATURE_ORDER}
    tr = pd.read_csv(PROJ_ROOT / "data/processed/train.csv", dtype=f_dtypes, low_memory=False)
    va = pd.read_csv(PROJ_ROOT / "data/processed/val.csv", dtype=f_dtypes, low_memory=False)
    te = pd.read_csv(PROJ_ROOT / "data/processed/test.csv", dtype=f_dtypes, low_memory=False)
    fx = pd.read_csv(PROJ_ROOT / "fixtures/sample_replay.csv", low_memory=False)

    for split_df in (tr, va, te):
        assert "original_row_count" in split_df.columns
        assert (split_df["original_row_count"] >= 1).all()

    tr_ids, va_ids, te_ids = set(tr["row_id"]), set(va["row_id"]), set(te["row_id"])
    assert len(tr_ids & va_ids) == 0
    assert len(tr_ids & te_ids) == 0
    assert len(va_ids & te_ids) == 0

    tr_vec = dp._features_byte_view(tr[list(dp.FEATURE_ORDER)].to_numpy(dtype=np.float32))
    va_vec = dp._features_byte_view(va[list(dp.FEATURE_ORDER)].to_numpy(dtype=np.float32))
    te_vec = dp._features_byte_view(te[list(dp.FEATURE_ORDER)].to_numpy(dtype=np.float32))

    assert len(np.intersect1d(tr_vec, va_vec)) == 0
    assert len(np.intersect1d(tr_vec, te_vec)) == 0
    assert len(np.intersect1d(va_vec, te_vec)) == 0

    cols_cfg = yaml.safe_load((PROJ_ROOT / "configs/columns.yaml").read_text(encoding="utf-8"))
    base_map = cols_cfg["base_fields"]
    fx_base = fx[[base_map[f] for f in dp.BASE_FIELDS]].rename(columns={v: k for k, v in base_map.items()})
    fx_vec = dp._features_byte_view(dp.derive_features(fx_base))

    tr_vec_set = set(tr_vec.tolist())
    va_vec_set = set(va_vec.tolist())
    te_vec_to_lbl = dict(zip(te_vec.tolist(), te["mapped_label"].tolist()))

    assert len(fx) == 500
    for v, lbl in zip(fx_vec.tolist(), fx["mapped_label"].tolist()):
        assert v in te_vec_to_lbl
        assert te_vec_to_lbl[v] == lbl
        assert v not in tr_vec_set
        assert v not in va_vec_set

    win = dp.find_port_spread_window(fx, window_sec=10.0, port_threshold=50)
    assert win is not None
    assert win["distinct_dst_ports"] > 50
    assert win["span_sec"] <= 10.0
