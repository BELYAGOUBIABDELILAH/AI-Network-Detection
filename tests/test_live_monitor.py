# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for loopback live capture, in-memory synthetic R3/R4 Scapy packets, calibrate (<1000 refusal & >=1000 acceptance), and deploy/ units."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from scapy.layers.inet import IP, TCP

import src.data_pipeline as dp
from src.feature_extractor import FlowExtractor
import src.flow_monitor as fm
from src.incident_engine import IncidentEngine, validate_incident_card
from src.layer3_zeroday import load_layer3_artifact, resolve_layer3_settings

PROJ_ROOT = Path(__file__).resolve().parent.parent


def test_live_capture_on_loopback_writes_zero_packets_to_disk(tmp_path: Path) -> None:
    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"pong")
        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def _traffic() -> None:
        time.sleep(0.4)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.2", 0))
            s.connect(("127.0.0.1", port))
            s.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            while s.recv(1024):
                pass

    threading.Thread(target=_traffic, daemon=True).start()
    out_jsonl = tmp_path / "alerts_live.jsonl"
    summary = fm.run_live(
        interface="lo",
        duration_sec=1.5,
        output_jsonl=out_jsonl,
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
    )
    srv.shutdown()

    assert summary["mode"] == "live"
    assert summary["packets_written_to_disk"] == 0
    assert summary["processed_packets"] > 0
    assert summary["dropped_packets"] == 0
    assert summary["flows_processed"] > 0
    assert out_jsonl.with_suffix(".stats.json").exists()

    assert list(tmp_path.rglob("*.pcap*")) == []
    assert list((PROJ_ROOT / "data").glob("*.pcap*")) == []

    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                card = json.loads(line)
                validate_incident_card(card)
                assert card["mode"] == "live"


def test_in_memory_synthetic_scapy_r3_and_r4_live_alerts(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "synthetic_live.jsonl"
    engine = IncidentEngine.from_config(
        mode="live",
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
        output_path=out_jsonl,
    )
    extractor = FlowExtractor(flow_timeout_sec=120.0, max_flows=1000)
    proc = fm.LivePacketProcessor(engine=engine, extractor=extractor)

    pkt_bad = IP(src="198.51.100.10", dst="10.0.0.5") / TCP(sport=40000, dport=80, flags="SF")
    pkt_bad.time = 1_700_000_000.0
    assert proc.process_scapy_packet(pkt_bad) is True

    for i in range(201):
        pkt_syn = IP(src="198.51.100.20", dst="10.0.0.5") / TCP(sport=50000 + (i % 10), dport=80, flags="S")
        pkt_syn.time = 1_700_000_010.0 + i * 0.005
        assert proc.process_scapy_packet(pkt_syn) is True

    stats = proc.shutdown()
    assert stats["processed_packets"] == 202
    cards = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rules_seen = {c["why_detected_evidence"].get("rule_id") for c in cards if c["what"]["detection_layer"] == 1}
    assert "R4_BAD_FLAGS" in rules_seen
    assert "R3_SYN_BURST" in rules_seen
    for c in cards:
        validate_incident_card(c)
        assert c["mode"] == "live"


def test_calibrate_refuses_under_1000_and_accepts_over_1000(tmp_path: Path) -> None:
    rng = np.random.RandomState(42)
    x_small = rng.uniform(1.0, 500.0, size=(999, len(dp.FEATURE_ORDER))).astype(np.float32)
    cal_out = tmp_path / "cal.json"
    with pytest.raises(ValueError, match="at least 1000"):
        fm.calibrate_from_features(
            x_small,
            config_path=PROJ_ROOT / "configs" / "config.yaml",
            project_root=PROJ_ROOT,
            output_path=cal_out,
        )
    assert not cal_out.exists()

    x_ok = rng.uniform(1.0, 500.0, size=(1200, len(dp.FEATURE_ORDER))).astype(np.float32)
    payload = fm.calibrate_from_features(
        x_ok,
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
        output_path=cal_out,
    )
    assert cal_out.exists()
    assert payload["clean_flow_count"] == 1200
    assert payload["isolation_forest_retrained"] is False
    assert set(payload["local_medians"].keys()) == set(dp.FEATURE_ORDER)
    assert set(payload["local_effective_iqrs"].keys()) == set(dp.FEATURE_ORDER)

    bundle, _ = load_layer3_artifact(
        PROJ_ROOT / "artifacts" / "models" / "layer3_zeroday.joblib",
        schema_path=PROJ_ROOT / "artifacts" / "feature_schema.json",
    )
    t_2017, _, _, mode_2017 = resolve_layer3_settings(bundle, {"calibration": {"threshold_mode": "2017"}}, project_root=PROJ_ROOT)
    assert mode_2017 == "2017" and t_2017 == pytest.approx(bundle["threshold_2017"])

    t_loc, meds_loc, _, mode_loc = resolve_layer3_settings(
        bundle,
        {"calibration": {"threshold_mode": "local", "local_calibration_path": str(cal_out), "use_local_medians_iqrs": True}},
        project_root=PROJ_ROOT,
    )
    assert mode_loc == "local" and t_loc == pytest.approx(payload["local_threshold"])
    assert meds_loc["flow_duration_us"] == pytest.approx(payload["local_medians"]["flow_duration_us"])


def test_deploy_systemd_units_and_ethtool_docs() -> None:
    mon = (PROJ_ROOT / "deploy" / "ai-ids-monitor.service").read_text(encoding="utf-8")
    dash = (PROJ_ROOT / "deploy" / "ai-ids-dashboard.service").read_text(encoding="utf-8")
    doc = (PROJ_ROOT / "deploy" / "README.md").read_text(encoding="utf-8")

    assert "User=ai-ids" in mon and "CAP_NET_RAW" in mon and ".venv/bin/python" in mon and "live" in mon
    assert "User=ai-ids" in dash and "127.0.0.1" in dash and "8501" in dash and ".venv/bin/streamlit" in dash
    assert "ethtool" in doc and "gro off" in doc and "lro off" in doc and "uv" in doc and "3.13" in doc


def test_standalone_cli_live_and_calibrate_dissect_packets_in_fresh_process(tmp_path: Path) -> None:
    """Verify python3 -m src.flow_monitor live & calibrate dissect packets in a fresh Python process without pre-imports."""
    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"pong")
        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_port
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    stop_evt = threading.Event()

    def _traffic_loop() -> None:
        while not stop_evt.is_set():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.bind(("127.0.0.2", 0))
                    s.connect(("127.0.0.1", port))
                    s.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                    while s.recv(1024):
                        pass
            except OSError:
                pass
            stop_evt.wait(0.25)

    t_thread = threading.Thread(target=_traffic_loop, daemon=True)
    t_thread.start()

    try:
        out_jsonl = tmp_path / "cli_live.jsonl"
        live_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.flow_monitor",
                "live",
                "--interface",
                "lo",
                "--duration",
                "3.0",
                "--output",
                str(out_jsonl),
                "--config",
                str(PROJ_ROOT / "configs" / "config.yaml"),
            ],
            cwd=str(PROJ_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert live_proc.returncode == 0, f"live CLI failed: {live_proc.stderr}"
        summary = json.loads(live_proc.stdout)
        assert summary["mode"] == "live"
        assert summary["packets_written_to_disk"] == 0
        assert summary["processed_packets"] > 0, f"Expected processed_packets > 0, got: {summary}"
        assert summary["ignored_packets"] == 0, f"Expected ignored_packets == 0, got: {summary}"
        assert summary["dropped_packets"] == 0
        assert summary["flows_processed"] > 0
        assert list(tmp_path.rglob("*.pcap*")) == []

        cal_out = tmp_path / "cli_cal.json"
        cal_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.flow_monitor",
                "calibrate",
                "--interface",
                "lo",
                "--duration",
                "2.5",
                "--output",
                str(cal_out),
                "--config",
                str(PROJ_ROOT / "configs" / "config.yaml"),
            ],
            cwd=str(PROJ_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert cal_proc.returncode == 1
        m = re.search(r"at least 1000 clean flows are required, got (\d+)\.", cal_proc.stdout)
        assert m is not None, f"Unexpected calibrate output: {cal_proc.stdout} | {cal_proc.stderr}"
        assert int(m.group(1)) > 0, f"calibrate ignored captured packets (got 0 flows): {cal_proc.stdout}"
        assert not cal_out.exists()
    finally:
        stop_evt.set()
        t_thread.join(timeout=3.0)
        srv.shutdown()
        srv.server_close()
