# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for allowlist suppression, False Alarm feedback, MITRE ATT&CK tags, Markdown export, and zero Telegram/webhook code."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import src.data_pipeline as dp
import src.flow_monitor as fm
from src.incident_engine import (
    AllowlistMatcher,
    IncidentEngine,
    append_false_alarm_feedback,
    incident_card_to_markdown,
    load_allowlist_rules,
    validate_incident_card,
)
from src.knowledge_base import get_mitre_attack
from src.layer1_rules import Layer1RuleEngine
import src.layer2_supervised as l2

PROJ_ROOT = Path(__file__).resolve().parent.parent


class _StubL2:
    def __init__(self, proba_row: list[float]) -> None:
        self._p = np.array([proba_row], dtype=np.float64)

    def predict_proba(self, X) -> np.ndarray:
        return np.repeat(self._p, len(X), axis=0)


class _StubExplainer:
    def shap_values(self, X) -> np.ndarray:
        arr = np.zeros((len(X), len(dp.FEATURE_ORDER), len(l2.CLASSES)), dtype=np.float32)
        arr[:, 0, :] = 0.5
        return arr


class _StubL3:
    def __init__(self, val: float) -> None:
        self._val = val

    def decision_function(self, X) -> np.ndarray:
        return np.full(len(X), self._val, dtype=np.float64)


def _build_engine(tmp_path: Path, allowlist_rules: list[dict] | None = None, l2_proba: list[float] | None = None, dos_scope: str = "network") -> IncidentEngine:
    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    rules = {
        "rules": {
            "R1_BLOCKLIST": {"enabled": True, "modes": ["replay", "live"], "class": "UNKNOWN", "blocklist_ips": []},
            "R2_PORT_SPREAD": {"enabled": True, "modes": ["replay", "live"], "class": "PORTSCAN", "window_sec": 10.0, "distinct_ports_threshold": 50},
            "R3_SYN_BURST": {"enabled": True, "modes": ["live"], "class": "DOS_DDOS", "window_sec": 5.0, "syn_without_ack_threshold": 200},
            "R4_BAD_FLAGS": {"enabled": True, "modes": ["live"], "class": "PORTSCAN", "bad_flag_patterns": ["SYN_FIN", "NULL", "FIN_PSH_URG"]},
        }
    }
    return IncidentEngine(
        mode="replay",
        output_path=tmp_path / "alerts.jsonl",
        l1_engine=Layer1RuleEngine(rules),
        l2_model=_StubL2(l2_proba or [0.001, 0.999, 0.0, 0.0, 0.0, 0.0]),
        l2_threshold=0.99,
        l3_bundle={"model": _StubL3(-0.5), "sorted_val_benign_scores": np.linspace(-0.2, 0.2, 101, dtype=np.float32)},
        l3_threshold=0.10,
        l3_medians={f: 1.0 for f in dp.FEATURE_ORDER},
        l3_iqrs={f: 1.0 for f in dp.FEATURE_ORDER},
        schema_path=schema_path,
        shap_explainer=_StubExplainer(),
        allowlist_rules=allowlist_rules,
        dos_scope=dos_scope,
    )


def test_mitre_attack_fixed_mapping_and_incident_cards(tmp_path: Path) -> None:
    assert get_mitre_attack("PORTSCAN") == "T1046"
    assert get_mitre_attack("BRUTE_FORCE") == "T1110"
    assert get_mitre_attack("DOS_DDOS", dos_scope="network") == "T1498"
    assert get_mitre_attack("DOS_DDOS", dos_scope="endpoint") == "T1499"
    assert get_mitre_attack("WEB_ATTACK") == "T1190"
    assert get_mitre_attack("BOTNET") is None
    assert get_mitre_attack("UNKNOWN") is None

    x_one = dp.derive_features(1000.0, 4.0, 2.0, 200.0, 100.0, 1.0, 0.0)
    expected = {
        "DOS_DDOS": "T1498",
        "PORTSCAN": "T1046",
        "BRUTE_FORCE": "T1110",
        "WEB_ATTACK": "T1190",
        "BOTNET": None,
    }
    for idx, cls in enumerate(l2.CLASSES):
        if cls == "BENIGN":
            continue
        p = [0.0] * 6
        p[idx] = 0.995
        p[0] = 0.005
        eng = _build_engine(tmp_path / cls, l2_proba=p)
        card = eng.process_flow(
            features_row=x_one,
            src_ip="10.0.0.1",
            src_port=1111,
            dst_ip="10.0.0.2",
            dst_port=80,
            protocol="TCP",
            timestamp="2017-07-03 12:00:00.000000",
        )
        assert card is not None
        validate_incident_card(card)
        assert card["mitre_attack"] == expected[cls]
        assert card["suppressed"] is False

    eng_ep = _build_engine(tmp_path / "dos_ep", l2_proba=[0.001, 0.999, 0.0, 0.0, 0.0, 0.0], dos_scope="endpoint")
    c_ep = eng_ep.process_flow(
        features_row=x_one,
        src_ip="10.0.0.1",
        src_port=1111,
        dst_ip="10.0.0.2",
        dst_port=80,
        protocol="TCP",
        timestamp="2017-07-03 12:00:00.000000",
    )
    assert c_ep is not None and c_ep["mitre_attack"] == "T1499"


def test_allowlist_default_empty_and_suppression_logging(tmp_path: Path) -> None:
    default_rules = load_allowlist_rules(PROJ_ROOT / "configs" / "allowlist.yaml")
    assert default_rules == []

    matcher = AllowlistMatcher([{"src_ip": "192.168.1.99", "dst_port": 443, "reason": "Trusted monitor"}])
    assert matcher.match(src_ip="192.168.1.99", src_port=1000, dst_ip="10.0.0.5", dst_port=443, protocol="TCP", attack_type="DOS_DDOS") == (True, "Trusted monitor")
    assert matcher.match(src_ip="192.168.1.99", src_port=1000, dst_ip="10.0.0.5", dst_port=80, protocol="TCP", attack_type="DOS_DDOS") == (False, None)

    eng = _build_engine(tmp_path, allowlist_rules=[{"src_ip": "192.168.1.99", "dst_port": 443, "reason": "Trusted monitor"}])
    x_one = dp.derive_features(1000.0, 4.0, 2.0, 200.0, 100.0, 1.0, 0.0)

    c_sup = eng.process_flow(
        features_row=x_one,
        src_ip="192.168.1.99",
        src_port=1234,
        dst_ip="10.0.0.5",
        dst_port=443,
        protocol="TCP",
        timestamp="2017-07-03 12:00:00.000000",
    )
    c_act = eng.process_flow(
        features_row=x_one,
        src_ip="192.168.1.55",
        src_port=1235,
        dst_ip="10.0.0.5",
        dst_port=80,
        protocol="TCP",
        timestamp="2017-07-03 12:00:01.000000",
    )
    eng.close()

    assert c_sup is not None and c_sup["suppressed"] is True
    assert c_act is not None and c_act["suppressed"] is False
    assert eng.stats["logged_alerts_total"] == 2
    assert eng.stats["suppressed_alerts_total"] == 1
    assert eng.stats["alerts_total"] == 1
    assert eng.stats["layer_alert_counts"]["2"] == 1
    assert eng.stats["class_alert_counts"]["DOS_DDOS"] == 1

    lines = [json.loads(l) for l in (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    assert lines[0]["suppressed"] is True
    assert lines[1]["suppressed"] is False


def test_markdown_export_and_local_false_alarm_feedback(tmp_path: Path) -> None:
    eng = _build_engine(tmp_path)
    x_one = dp.derive_features(1000.0, 4.0, 2.0, 200.0, 100.0, 1.0, 0.0)
    card = eng.process_flow(
        features_row=x_one,
        src_ip="10.0.0.1",
        src_port=5000,
        dst_ip="10.0.0.2",
        dst_port=80,
        protocol="TCP",
        timestamp="2017-07-03 12:00:00.000000",
    )
    eng.close()
    assert card is not None

    md = incident_card_to_markdown(card)
    assert f"# Incident Report: {card['what']['attack_type']}" in md
    assert card["incident_id"] in md
    assert "T1498" in md
    assert "Recommended Next Steps" in md

    crafted = dict(card)
    crafted["what"] = dict(card["what"], summary="Alert\n## Injected [link](https://evil.example)")
    crafted["where"] = dict(card["where"], server_name="srv`[x](https://evil.example)")
    crafted["why_detected_evidence"] = {"matched_lines": ["```injected```"]}
    crafted_md = incident_card_to_markdown(crafted)
    assert "\n## Injected" not in crafted_md
    assert "`` srv`[x](https://evil.example) ``" in crafted_md
    assert "````json\n" in crafted_md
    assert "\n````\n" in crafted_md

    fb_path = tmp_path / "feedback.jsonl"
    rec = append_false_alarm_feedback(card, fb_path, mode="replay", note="benign test")
    assert rec["label"] == "false_alarm"
    assert rec["auto_retrain"] is False
    written = [json.loads(l) for l in fb_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(written) == 1 and written[0]["incident_id"] == card["incident_id"]


def test_dashboard_mitre_export_and_false_alarm_button(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fm.run_replay(
        input_csv=PROJ_ROOT / "fixtures" / "sample_replay.csv",
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
        overwrite_output=True,
    )
    fb_file = PROJ_ROOT / "data" / "feedback.jsonl"
    before_lines = len(fb_file.read_text(encoding="utf-8").splitlines()) if fb_file.exists() else 0

    at = AppTest.from_file(str(PROJ_ROOT / "src" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any(b.label == "Flag as False Alarm" for b in at.button)

    try:
        at.button(key="btn_flag_false_alarm").click().run()
        assert not at.exception
        after_lines = fb_file.read_text(encoding="utf-8").splitlines()
        assert len(after_lines) == before_lines + 1
        last_rec = json.loads(after_lines[-1])
        assert last_rec["label"] == "false_alarm" and last_rec["auto_retrain"] is False
    finally:
        if fb_file.exists():
            lines = fb_file.read_text(encoding="utf-8").splitlines()
            trimmed = lines[:before_lines]
            if trimmed:
                fb_file.write_text("\n".join(trimmed) + "\n", encoding="utf-8")
            else:
                fb_file.unlink()


def test_no_telegram_webhook_or_n8n_in_code_or_configs() -> None:
    pattern = re.compile(r"(telegram|webhook|n8n)", re.IGNORECASE)
    for folder in ("src", "configs", "deploy", "fixtures"):
        p = PROJ_ROOT / folder
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if f.is_file() and f.suffix in {".py", ".yaml", ".yml", ".service", ".md", ".json", ".txt"}:
                txt = f.read_text(encoding="utf-8", errors="ignore")
                assert not pattern.search(txt), f"Unexpected Telegram/webhook/n8n reference in {f}"
