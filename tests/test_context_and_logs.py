# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for in-memory DNS/TLS SNI extraction and read-only web log detector."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import Ether

import src.data_pipeline as dp
from src.feature_extractor import (
    FlowExtractor,
    extract_dns_query_name,
    extract_tls_sni,
    parse_scapy_packet,
)
import src.flow_monitor as fm
from src.incident_engine import IncidentEngine, validate_incident_card
from src.layer1_rules import Layer1RuleEngine
import src.layer2_supervised as l2
from src.web_log_detector import analyze_web_access_log, mask_sensitive_log_line

PROJ_ROOT = Path(__file__).resolve().parent.parent


def _build_dns_query_bytes(domain: str) -> bytes:
    header = struct.pack("!HHHHHH", 0x1234, 0x0100, 1, 0, 0, 0)
    qname = b"".join(bytes([len(lbl)]) + lbl.encode("ascii") for lbl in domain.split(".")) + b"\x00"
    question = qname + struct.pack("!HH", 1, 1)
    return header + question


def _build_tls_client_hello(sni: str | None) -> bytes:
    ext_bytes = b""
    if sni is not None:
        host_b = sni.encode("ascii")
        sni_entry = struct.pack("!BH", 0, len(host_b)) + host_b
        sni_list = struct.pack("!H", len(sni_entry)) + sni_entry
        ext_bytes = struct.pack("!HH", 0x0000, len(sni_list)) + sni_list
    body = (
        struct.pack("!H", 0x0303)
        + (b"\x11" * 32)
        + b"\x00"
        + struct.pack("!HH", 2, 0x1301)
        + b"\x01\x00"
        + struct.pack("!H", len(ext_bytes))
        + ext_bytes
    )
    hs = b"\x01" + len(body).to_bytes(3, "big") + body
    rec = struct.pack("!BHH", 0x16, 0x0301, len(hs)) + hs
    return rec


def test_dns_and_tls_sni_extraction_in_memory_and_limitations() -> None:
    dns_payload = _build_dns_query_bytes("Suspicious.Example.COM")
    assert extract_dns_query_name(dns_payload) == "suspicious.example.com"
    assert extract_dns_query_name(struct.pack("!H", len(dns_payload)) + dns_payload, is_tcp=True) == "suspicious.example.com"

    dns_resp = struct.pack("!HHHHHH", 0x1234, 0x8180, 1, 0, 0, 0) + dns_payload[12:]
    assert extract_dns_query_name(dns_resp) is None
    assert extract_dns_query_name(b"\x00\x01") is None

    hello = _build_tls_client_hello("Malicious-C2.Example.ORG")
    assert extract_tls_sni(hello) == "malicious-c2.example.org"
    assert extract_tls_sni(_build_tls_client_hello(None)) is None
    assert extract_tls_sni(b"\x17\x03\x03\x00\x05hello") is None
    assert extract_tls_sni(_build_tls_client_hello("bad`[x](http://x).example")) is None
    assert extract_tls_sni(_build_tls_client_hello("bad<tag>.example")) is None
    assert extract_dns_query_name(_build_dns_query_bytes("bad`host.example")) is None

    fr_doc = (PROJ_ROOT / "docs" / "flow_rules.md").read_text(encoding="utf-8")
    assert "Encrypted DNS" in fr_doc and "ECH" in fr_doc


def test_live_processor_attaches_server_name_never_model_feature(tmp_path: Path) -> None:
    class _L2Alert:
        def predict_proba(self, X):
            assert list(X.columns) == list(dp.FEATURE_ORDER)
            assert len(X.columns) == 12
            return np.repeat(np.array([[0.001, 0.0, 0.0, 0.0, 0.0, 0.999]], dtype=np.float64), len(X), axis=0)

    class _Expl:
        def shap_values(self, X):
            arr = np.zeros((len(X), 12, len(l2.CLASSES)), dtype=np.float32)
            arr[:, 0, :] = 0.7
            return arr

    class _L3:
        def decision_function(self, X):
            return np.full(len(X), -0.5, dtype=np.float64)

    schema_path = PROJ_ROOT / "artifacts" / "feature_schema.json"
    rules = {
        "rules": {
            "R1_BLOCKLIST": {"enabled": True, "modes": ["replay", "live"], "class": "UNKNOWN", "blocklist_ips": []},
            "R2_PORT_SPREAD": {"enabled": True, "modes": ["replay", "live"], "class": "PORTSCAN", "window_sec": 10.0, "distinct_ports_threshold": 50},
            "R3_SYN_BURST": {"enabled": True, "modes": ["live"], "class": "DOS_DDOS", "window_sec": 5.0, "syn_without_ack_threshold": 200},
            "R4_BAD_FLAGS": {"enabled": True, "modes": ["live"], "class": "PORTSCAN", "bad_flag_patterns": ["SYN_FIN", "NULL", "FIN_PSH_URG"]},
        }
    }
    out_jsonl = tmp_path / "live_sni.jsonl"
    engine = IncidentEngine(
        mode="live",
        output_path=out_jsonl,
        l1_engine=Layer1RuleEngine(rules),
        l2_model=_L2Alert(),
        l2_threshold=0.99,
        l3_bundle={"model": _L3(), "sorted_val_benign_scores": np.linspace(-0.2, 0.2, 101, dtype=np.float32)},
        l3_threshold=0.10,
        l3_medians={f: 1.0 for f in dp.FEATURE_ORDER},
        l3_iqrs={f: 1.0 for f in dp.FEATURE_ORDER},
        schema_path=schema_path,
        shap_explainer=_Expl(),
    )
    extractor = FlowExtractor(flow_timeout_sec=120.0, max_flows=100)
    proc = fm.LivePacketProcessor(engine=engine, extractor=extractor)

    pkt_dns = Ether() / IP(src="10.0.0.5", dst="8.8.8.8") / UDP(sport=51000, dport=53) / _build_dns_query_bytes("c2.beacon.test")
    pkt_dns.time = 1000.0
    pinfo_dns = parse_scapy_packet(pkt_dns)
    assert pinfo_dns is not None and pinfo_dns.server_name == "c2.beacon.test"
    proc.process_scapy_packet(pkt_dns)

    pkt_tls = Ether() / IP(src="10.0.0.6", dst="93.184.216.34") / TCP(sport=52000, dport=443, flags="PA") / _build_tls_client_hello("cdn.beacon.test")
    pkt_tls.time = 1001.0
    pinfo_tls = parse_scapy_packet(pkt_tls)
    assert pinfo_tls is not None and pinfo_tls.server_name == "cdn.beacon.test"
    proc.process_scapy_packet(pkt_tls)

    proc.shutdown()
    assert list(tmp_path.rglob("*.pcap*")) == []
    cards = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {c["where"].get("server_name") for c in cards}
    assert "c2.beacon.test" in names
    assert "cdn.beacon.test" in names
    for c in cards:
        validate_incident_card(c)


def test_web_log_detector_rules_masking_and_card_schema(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "web_alerts.jsonl"
    cards = analyze_web_access_log(
        PROJ_ROOT / "fixtures" / "sample_access.log",
        server_ip="10.0.0.10",
        mode="replay",
        output_jsonl=out_jsonl,
        failed_login_threshold=5,
    )
    assert len(cards) == 3
    by_rule = {c["why_detected_evidence"]["rule_id"]: c for c in cards}
    assert set(by_rule.keys()) == {"WL1_SQLI", "WL2_PATH_PROBE", "WL3_FAILED_LOGIN"}

    assert all(c["where"]["src_ip"] != "10.0.0.50" for c in cards)

    assert by_rule["WL1_SQLI"]["what"]["attack_type"] == "WEB_ATTACK"
    assert by_rule["WL1_SQLI"]["mitre_attack"] == "T1190"
    assert by_rule["WL1_SQLI"]["when"]["flow_count"] == 2

    assert by_rule["WL2_PATH_PROBE"]["what"]["attack_type"] == "WEB_ATTACK"
    assert by_rule["WL2_PATH_PROBE"]["mitre_attack"] == "T1190"
    assert by_rule["WL2_PATH_PROBE"]["when"]["flow_count"] == 3

    assert by_rule["WL3_FAILED_LOGIN"]["what"]["attack_type"] == "BRUTE_FORCE"
    assert by_rule["WL3_FAILED_LOGIN"]["mitre_attack"] == "T1110"
    assert by_rule["WL3_FAILED_LOGIN"]["when"]["flow_count"] == 6

    raw_out = out_jsonl.read_text(encoding="utf-8")
    for secret in ("tok_synthetic_998877", "SyntheticSecretPass1", "ak_synthetic_12345", "SyntheticClientSecret9"):
        assert secret not in raw_out, f"Unmasked secret leaked into web_log card: {secret}"
    assert "***REDACTED***" in raw_out

    for c in cards:
        validate_incident_card(c)
        assert c["what"]["detection_layer"] == 1
        assert c["what"]["confidence"] is None
        assert c["source"] == "web_log"
        assert c["why_detected_evidence"]["source"] == "web_log"
        assert c["why_detected_evidence"]["post_bodies_visible"] is False
        assert c["where"]["protocol"] == "HTTP"
        assert c["where"]["src_port"] is None
        assert c["where"]["dst_port"] is None
        assert c["when"]["flow_count"] == len(c["why_detected_evidence"]["matched_lines"])

    masked = mask_sensitive_log_line('1.2.3.4 "GET /api?access_token=abc123 HTTP/1.1" Bearer eyJhbGciOiJIUzI1NiJ9')
    assert "abc123" not in masked and "eyJhbGciOiJIUzI1NiJ9" not in masked
    assert masked.count("***REDACTED***") == 2

    masked_ext = mask_sensitive_log_line(
        '1.2.3.4 "GET /cb?oauth_token=tok1%26next=ok&csrf_token=tok2&sig=s3&private_key=pk4 HTTP/1.1" '
        '"https://alice:Pass99@example.com/login" Digest dval1 Token tval2 ApiKey kval3'
    )
    for leak in ("tok1", "tok2", "s3", "pk4", "alice", "Pass99", "dval1", "tval2", "kval3"):
        assert leak not in masked_ext
    assert "next=ok" in masked_ext
    assert masked_ext.count("***REDACTED***") == 8
