# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Unit and integration tests for Layer 1 rules, Layer 3, Knowledge Base, Incident Engine, and Replay."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import src.data_pipeline as dp
import src.flow_monitor as fm
from src.incident_engine import IncidentEngine, validate_incident_card
from src.knowledge_base import KNOWLEDGE_BASE, get_knowledge_entry
from src.layer1_rules import ACK_FLAG, FIN_FLAG, PSH_FLAG, RST_FLAG, SYN_FLAG, URG_FLAG, Layer1RuleEngine
import src.layer2_supervised as l2
import src.layer3_zeroday as l3

PROJ_ROOT = Path(__file__).resolve().parent.parent


def _normal_handshake_packets(engine: Layer1RuleEngine, start_t: float = 1000.0) -> list[object]:
    """Simulate a normal TCP 3-way handshake + data + FIN/ACK teardown."""
    seq = [
        ("10.0.0.2", "10.0.0.10", 443, "TCP", SYN_FLAG, start_t),
        ("10.0.0.10", "10.0.0.2", 50000, "TCP", SYN_FLAG | ACK_FLAG, start_t + 0.001),
        ("10.0.0.2", "10.0.0.10", 443, "TCP", ACK_FLAG, start_t + 0.002),
        ("10.0.0.2", "10.0.0.10", 443, "TCP", PSH_FLAG | ACK_FLAG, start_t + 0.010),
        ("10.0.0.2", "10.0.0.10", 443, "TCP", FIN_FLAG | ACK_FLAG, start_t + 0.050),
        ("10.0.0.10", "10.0.0.2", 50000, "TCP", FIN_FLAG | ACK_FLAG, start_t + 0.051),
        ("10.0.0.2", "10.0.0.10", 443, "TCP", RST_FLAG, start_t + 0.060),
    ]
    out = []
    for sip, dip, dport, proto, flags, ts in seq:
        out.append(
            engine.evaluate_packet(
                src_ip=sip,
                dst_ip=dip,
                dst_port=dport,
                protocol=proto,
                tcp_flags=flags,
                timestamp_sec=ts,
                mode="live",
            )
        )
    return out


def test_layer1_every_rule_positive_and_normal_handshake_quiet() -> None:
    base_rules = {
        "rules": {
            "R1_BLOCKLIST": {"enabled": True, "modes": ["replay", "live"], "class": "UNKNOWN", "blocklist_ips": ["203.0.113.99"]},
            "R2_PORT_SPREAD": {"enabled": True, "modes": ["replay", "live"], "class": "PORTSCAN", "window_sec": 10.0, "distinct_ports_threshold": 50},
            "R3_SYN_BURST": {"enabled": True, "modes": ["live"], "class": "DOS_DDOS", "window_sec": 5.0, "syn_without_ack_threshold": 200},
            "R4_BAD_FLAGS": {"enabled": True, "modes": ["live"], "class": "PORTSCAN", "bad_flag_patterns": ["SYN_FIN", "NULL", "FIN_PSH_URG"]},
        }
    }

    eng = Layer1RuleEngine(base_rules)
    handshake_res = _normal_handshake_packets(eng, start_t=100.0)
    assert all(m is None for m in handshake_res)

    m_r1 = eng.evaluate_flow(src_ip="203.0.113.99", dst_ip="10.0.0.10", dst_port=80, timestamp_sec=200.0, mode="replay")
    assert m_r1 is not None and m_r1.rule_id == "R1_BLOCKLIST" and m_r1.attack_class == "UNKNOWN"

    eng.reset()
    for port in range(1, 51):
        m = eng.evaluate_flow(src_ip="192.168.1.50", dst_ip="10.0.0.10", dst_port=port, timestamp_sec=300.0 + port * 0.05, mode="replay")
        assert m is None
    m_r2 = eng.evaluate_flow(src_ip="192.168.1.50", dst_ip="10.0.0.10", dst_port=51, timestamp_sec=303.0, mode="replay")
    assert m_r2 is not None and m_r2.rule_id == "R2_PORT_SPREAD" and m_r2.attack_class == "PORTSCAN" and m_r2.observed_value == 51

    eng.reset()
    for i in range(200):
        m = eng.evaluate_packet(src_ip="198.51.100.7", dst_ip="10.0.0.10", dst_port=80, protocol="TCP", tcp_flags=SYN_FLAG, timestamp_sec=400.0 + i * 0.01, mode="live", check_port_spread=False)
        assert m is None
    m_r3 = eng.evaluate_packet(src_ip="198.51.100.7", dst_ip="10.0.0.10", dst_port=80, protocol="TCP", tcp_flags=SYN_FLAG, timestamp_sec=402.5, mode="live", check_port_spread=False)
    assert m_r3 is not None and m_r3.rule_id == "R3_SYN_BURST" and m_r3.attack_class == "DOS_DDOS" and m_r3.observed_value == 201
    eng.reset()
    m_r3_rep = eng.evaluate_packet(src_ip="198.51.100.7", dst_ip="10.0.0.10", dst_port=80, protocol="TCP", tcp_flags=SYN_FLAG, timestamp_sec=400.0, mode="replay")
    assert m_r3_rep is None

    for bad_flags, expected_pat in [
        (SYN_FLAG | FIN_FLAG, "SYN_FIN"),
        (0, "NULL"),
        (FIN_FLAG | PSH_FLAG | URG_FLAG, "FIN_PSH_URG"),
    ]:
        eng.reset()
        m_r4 = eng.evaluate_packet(src_ip="198.51.100.8", dst_ip="10.0.0.10", dst_port=80, protocol="TCP", tcp_flags=bad_flags, timestamp_sec=500.0, mode="live")
        assert m_r4 is not None and m_r4.rule_id == "R4_BAD_FLAGS" and m_r4.attack_class == "PORTSCAN" and m_r4.observed_value == expected_pat

    eng.reset()
    assert eng.evaluate_packet(src_ip="198.51.100.8", dst_ip="10.0.0.10", dst_port=53, protocol="UDP", tcp_flags=0, timestamp_sec=500.0, mode="live") is None


def test_layer3_schema_mismatch_and_iqr_fallback(tmp_path: Path) -> None:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    l3_path = PROJ_ROOT / "artifacts" / "models" / "layer3_zeroday.joblib"
    assert l3_path.exists(), "Missing layer3_zeroday.joblib"

    bundle, meta = l3.load_layer3_artifact(l3_path, schema_path=schema_path)
    assert meta["feature_order"] == list(dp.FEATURE_ORDER)
    assert meta["dtype"] == "float32"
    assert 0.015 <= meta["actual_val_benign_fpr"] <= 0.025

    x_bad = np.ones((2, len(dp.FEATURE_ORDER)), dtype=np.float64)
    with pytest.raises(ValueError, match="dtype mismatch"):
        l3.compute_anomaly_scores(bundle["model"], x_bad, schema_path=schema_path)

    bad_bundle = dict(bundle)
    bad_bundle["feature_order"] = list(reversed(dp.FEATURE_ORDER))
    bad_path = tmp_path / "bad_l3.joblib"
    joblib.dump(bad_bundle, bad_path)
    with pytest.raises(ValueError, match="feature_order mismatch"):
        l3.load_layer3_artifact(bad_path, schema_path=schema_path)

    const_df = pd.DataFrame(
        {col: np.full(10, 5.0 if i == 0 else float(i), dtype=np.float32) for i, col in enumerate(dp.FEATURE_ORDER)}
    )
    meds, raw_iqrs, eff_iqrs = l3.compute_medians_and_iqrs(const_df, schema_path=schema_path)
    assert all(raw_iqrs[f] == 0.0 for f in dp.FEATURE_ORDER)
    assert all(eff_iqrs[f] == 1.0 for f in dp.FEATURE_ORDER)
    row = {f: meds[f] for f in dp.FEATURE_ORDER}
    row["syn_flag_cnt"] = meds["syn_flag_cnt"] + 7.0
    top3 = l3.top_deviating_features(row, meds, eff_iqrs, top_k=3)
    assert top3[0]["feature"] == "syn_flag_cnt" and top3[0]["benign_iqr"] == 1.0 and top3[0]["deviation"] == 7.0


class _DummyL2Model:
    """Deterministic stub predicting specific probability vector for testing every class & arbitration."""

    def __init__(self, proba_row: list[float]) -> None:
        self._proba = np.array([proba_row], dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.repeat(self._proba, len(X), axis=0)


class _DummyExplainer:
    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        arr = np.zeros((n, len(dp.FEATURE_ORDER), len(l2.CLASSES)), dtype=np.float32)
        for c in range(len(l2.CLASSES)):
            arr[:, 0, c] = 0.85
            arr[:, 5, c] = -0.42
            arr[:, 10, c] = 0.31
        return arr


class _DummyIsoModel:
    def __init__(self, decision_val: float) -> None:
        self._val = float(decision_val)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self._val, dtype=np.float64)


def _make_engine(
    tmp_path: Path,
    *,
    blocklist: list[str] | None = None,
    l2_proba: list[float] | None = None,
    l3_decision: float = 0.5,
) -> IncidentEngine:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    rules = {
        "rules": {
            "R1_BLOCKLIST": {"enabled": True, "modes": ["replay", "live"], "class": "UNKNOWN", "blocklist_ips": blocklist or []},
            "R2_PORT_SPREAD": {"enabled": True, "modes": ["replay", "live"], "class": "PORTSCAN", "window_sec": 10.0, "distinct_ports_threshold": 50},
            "R3_SYN_BURST": {"enabled": True, "modes": ["live"], "class": "DOS_DDOS", "window_sec": 5.0, "syn_without_ack_threshold": 200},
            "R4_BAD_FLAGS": {"enabled": True, "modes": ["live"], "class": "PORTSCAN", "bad_flag_patterns": ["SYN_FIN", "NULL", "FIN_PSH_URG"]},
        }
    }
    l1 = Layer1RuleEngine(rules)
    proba = l2_proba or [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    meds = {f: 1.0 for f in dp.FEATURE_ORDER}
    iqrs = {f: 1.0 for f in dp.FEATURE_ORDER}
    l3_bundle = {
        "model": _DummyIsoModel(l3_decision),
        "sorted_val_benign_scores": np.linspace(-0.2, 0.2, 1001, dtype=np.float32),
    }
    return IncidentEngine(
        mode="replay",
        output_path=tmp_path / "alerts.jsonl",
        l1_engine=l1,
        l2_model=_DummyL2Model(proba),
        l2_threshold=0.99,
        l3_bundle=l3_bundle,
        l3_threshold=0.10,
        l3_medians=meds,
        l3_iqrs=iqrs,
        grouping_window_sec=60.0,
        schema_path=schema_path,
        shap_explainer=_DummyExplainer(),
    )


def test_every_class_and_layer_produces_valid_card_and_arbitration(tmp_path: Path) -> None:
    x_one = dp.derive_features(1000.0, 4.0, 2.0, 240.0, 120.0, 1.0, 0.0)
    assert set(KNOWLEDGE_BASE.keys()) == (set(l2.CLASSES) - {"BENIGN"}) | {"UNKNOWN"}
    for cls in KNOWLEDGE_BASE:
        entry = get_knowledge_entry(cls)
        assert entry["severity"] in {"CRITICAL", "HIGH", "MEDIUM"}

    for idx, cls in enumerate(l2.CLASSES):
        if cls == "BENIGN":
            eng = _make_engine(tmp_path / f"b_{cls}", l2_proba=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], l3_decision=0.5)
            card = eng.process_flow(features_row=x_one, src_ip="10.0.0.1", src_port=1111, dst_ip="10.0.0.2", dst_port=80, protocol="TCP", timestamp="2017-07-03 12:00:00.000000")
            assert card is None
            continue
        p = [0.0] * 6
        p[idx] = 0.995
        p[0] = 0.005
        eng = _make_engine(tmp_path / f"l2_{cls}", l2_proba=p, l3_decision=-0.5)
        card = eng.process_flow(features_row=x_one, src_ip="10.0.0.1", src_port=1111, dst_ip="10.0.0.2", dst_port=80, protocol="TCP", timestamp="2017-07-03 12:00:00.000000")
        assert card is not None
        validate_incident_card(card)
        assert card["what"]["attack_type"] == cls
        assert card["what"]["detection_layer"] == 2
        assert card["what"]["confidence"] == pytest.approx(0.995)

    eng_l1 = _make_engine(tmp_path / "l1_unk", blocklist=["198.51.100.5"], l2_proba=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    card_l1 = eng_l1.process_flow(features_row=x_one, src_ip="198.51.100.5", src_port=1234, dst_ip="10.0.0.2", dst_port=80, protocol="TCP", timestamp="2017-07-03 12:00:00.000000")
    assert card_l1 is not None
    validate_incident_card(card_l1)
    assert card_l1["what"]["detection_layer"] == 1
    assert card_l1["what"]["attack_type"] == "UNKNOWN"
    assert card_l1["what"]["confidence"] is None

    eng_ovr = _make_engine(tmp_path / "l1_ovr", blocklist=["198.51.100.5"], l2_proba=[0.001, 0.999, 0.0, 0.0, 0.0, 0.0])
    card_ovr = eng_ovr.process_flow(features_row=x_one, src_ip="198.51.100.5", src_port=1234, dst_ip="10.0.0.2", dst_port=80, protocol="TCP", timestamp="2017-07-03 12:00:00.000000")
    assert card_ovr is not None
    validate_incident_card(card_ovr)
    assert card_ovr["what"]["detection_layer"] == 2
    assert card_ovr["what"]["attack_type"] == "DOS_DDOS"
    assert card_ovr["why_detected_evidence"]["layer1_rule"]["rule_id"] == "R1_BLOCKLIST"

    eng_l3 = _make_engine(tmp_path / "l3_only", l2_proba=[0.90, 0.10, 0.0, 0.0, 0.0, 0.0], l3_decision=-0.15)
    card_l3 = eng_l3.process_flow(features_row=x_one, src_ip="10.0.0.9", src_port=4000, dst_ip="10.0.0.2", dst_port=80, protocol="TCP", timestamp="2017-07-03 12:00:00.000000")
    assert card_l3 is not None
    validate_incident_card(card_l3)
    assert card_l3["what"]["detection_layer"] == 3
    assert card_l3["what"]["attack_type"] == "UNKNOWN"
    assert card_l3["what"]["confidence"] is None
    assert 0.0 <= card_l3["why_detected_evidence"]["anomaly_percentile"] <= 100.0


def test_grouping_1000_similar_flows_within_60s(tmp_path: Path) -> None:
    x_one = dp.derive_features(2_000_000.0, 10.0, 5.0, 500.0, 250.0, 1.0, 0.0)
    eng = _make_engine(tmp_path, l2_proba=[0.001, 0.999, 0.0, 0.0, 0.0, 0.0])

    t0 = datetime(2017, 7, 3, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(1000):
        ts = (t0 + timedelta(milliseconds=50 * i)).strftime("%Y-%m-%d %H:%M:%S.%f")
        eng.process_flow(
            features_row=x_one,
            src_ip="192.168.10.50",
            src_port=10000 + (i % 100),
            dst_ip="192.168.10.10",
            dst_port=80,
            protocol="TCP",
            timestamp=ts,
            duration_us=2_000_000.0,
        )
    eng.close()

    lines = (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2, f"Expected initial + 1 update line, got {len(lines)}"
    c1 = json.loads(lines[0])
    c2 = json.loads(lines[1])
    validate_incident_card(c1)
    validate_incident_card(c2)
    assert c1["incident_id"] == c2["incident_id"]
    assert c1["when"]["flow_count"] == 1
    assert c2["when"]["flow_count"] == 1000
    assert c2["when"]["duration_sec"] == pytest.approx(51.95, abs=1e-4)


def test_replay_on_sample_fixture(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "alerts_replay.jsonl"
    summary = fm.run_replay(
        input_csv=PROJ_ROOT / "fixtures" / "sample_replay.csv",
        output_jsonl=out_jsonl,
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
        overwrite_output=True,
    )
    assert summary["raw_rows"] == 500
    assert summary["valid_flows"] == 500
    assert summary["alerts_total"] > 0
    assert summary["layer_alert_counts"]["1"] > 0
    assert out_jsonl.exists()

    records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) > 0
    for rec in records:
        validate_incident_card(rec)
        assert rec["mode"] == "replay"
