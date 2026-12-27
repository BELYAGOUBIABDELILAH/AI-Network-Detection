# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for Streamlit dashboard rendering, latest-record deduplication, replay e2e, and no clear-live button."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

import src.dashboard as dash
import src.flow_monitor as fm

PROJ_ROOT = Path(__file__).resolve().parent.parent


def test_load_latest_incidents_deduplicates_by_incident_id(tmp_path: Path) -> None:
    log_p = tmp_path / "alerts.jsonl"
    c1_init = {"incident_id": "id-1", "when": {"flow_count": 1}, "what": {"attack_type": "PORTSCAN"}}
    c2_init = {"incident_id": "id-2", "when": {"flow_count": 1}, "what": {"attack_type": "DOS_DDOS"}}
    c1_upd = {"incident_id": "id-1", "when": {"flow_count": 1000}, "what": {"attack_type": "PORTSCAN"}}
    log_p.write_text("\n".join([json.dumps(c1_init), json.dumps(c2_init), json.dumps(c1_upd)]) + "\n", encoding="utf-8")

    out = dash.load_latest_incidents(log_p)
    assert len(out) == 2
    assert out[0]["incident_id"] == "id-1" and out[0]["when"]["flow_count"] == 1000
    assert out[1]["incident_id"] == "id-2" and out[1]["when"]["flow_count"] == 1


def test_dashboard_source_has_no_clear_live_button_and_binds_localhost() -> None:
    src_txt = (PROJ_ROOT / "src" / "dashboard.py").read_text(encoding="utf-8")
    assert "127.0.0.1:8501" in src_txt
    assert "Clear Replay Alerts" in src_txt
    assert "Clear Live" not in src_txt


def test_end_to_end_replay_and_streamlit_apptest_both_modes() -> None:
    summary = fm.run_replay(
        input_csv=PROJ_ROOT / "fixtures" / "sample_replay.csv",
        config_path=PROJ_ROOT / "configs" / "config.yaml",
        project_root=PROJ_ROOT,
        overwrite_output=True,
    )
    assert summary["valid_flows"] == 500
    assert summary["alerts_total"] > 0

    at = AppTest.from_file(str(PROJ_ROOT / "src" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest replay exception: {at.exception}"
    btn_labels = [b.label for b in at.button]
    assert "Run Demo Replay" in btn_labels
    assert "Clear Replay Alerts" in btn_labels
    assert not any("live" in lbl.lower() and "clear" in lbl.lower() for lbl in btn_labels)

    at.selectbox("ids_mode").set_value("live").run()
    assert not at.exception, f"AppTest live exception: {at.exception}"
    live_btn_labels = [b.label for b in at.button]
    assert live_btn_labels == []


def _render_missing_bench_app(missing_path: str) -> None:
    from pathlib import Path
    import src.dashboard as dash
    dash._render_tab_benchmarks(Path(missing_path))


def test_dashboard_handles_missing_benchmark_results(tmp_path: Path) -> None:
    missing = str(tmp_path / "nonexistent_benchmark.json")
    at = AppTest.from_function(_render_missing_bench_app, args=(missing,), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("not found" in w.value.lower() for w in at.warning)
