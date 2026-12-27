# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Tests for public replay-only Streamlit Community Cloud demo (streamlit_app.py) and per-visitor isolation."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

from streamlit.testing.v1 import AppTest

PROJ_ROOT = Path(__file__).resolve().parent.parent

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
FORBIDDEN_DASHES = ("\u2014", "\u2013")
FORBIDDEN_PATHS = ("fixtures/", "artifacts/", "configs/", "data/", "src/", ".csv", ".json", ".jsonl", ".py")
FORBIDDEN_TERMS = (
    "fixture",
    "session state",
    "incident_id",
    "latest record",
    "layer 1",
    "layer 2",
    "layer 3",
    "original_row_count",
    "jsonl",
    "sample_replay.csv",
    "benchmark_results.json",
    "xgb_depth_10_est_300",
    "run_id",
    "per_unique_vector",
    "weighted_by_original_row_count",
)


def _copy_repo_without_data(dst_root: Path) -> Path:
    """Create an isolated project tree containing ONLY tracked/demo files and ZERO data/ directory."""
    for folder in ("configs", "fixtures", "src"):
        shutil.copytree(PROJ_ROOT / folder, dst_root / folder, ignore=shutil.ignore_patterns("__pycache__"))
    (dst_root / "artifacts" / "models").mkdir(parents=True, exist_ok=True)
    for fn in ("feature_schema.json", "benchmark_results.json"):
        src_f = PROJ_ROOT / "artifacts" / fn
        if src_f.exists():
            shutil.copy2(src_f, dst_root / "artifacts" / fn)
    for fn in (
        "layer2_production.joblib",
        "layer2_production.meta.json",
        "layer3_zeroday.joblib",
        "layer3_zeroday.meta.json",
    ):
        shutil.copy2(PROJ_ROOT / "artifacts" / "models" / fn, dst_root / "artifacts" / "models" / fn)
    shutil.copy2(PROJ_ROOT / "streamlit_app.py", dst_root / "streamlit_app.py")
    assert not (dst_root / "data").exists()
    return dst_root / "streamlit_app.py"


def _collect_visible_demo_strings(at: AppTest) -> list[str]:
    """Collect all visible UI text strings rendered outside collapsed Raw JSON."""
    texts: list[str] = []
    texts.extend(t.value for t in at.title)
    texts.extend(h.value for h in at.header)
    texts.extend(s.value for s in at.subheader)
    texts.extend(m.value for m in at.markdown)
    texts.extend(c.value for c in at.caption)
    texts.extend(i.value for i in at.info)
    texts.extend(w.value for w in at.warning)
    texts.extend(s.value for s in at.success)
    for m in at.metric:
        texts.extend([m.label, str(m.value)])
    for b in at.button:
        texts.append(b.label)
    for sb in at.selectbox:
        texts.append(sb.label)
        texts.extend(str(o) for o in sb.options)
    for ms in at.multiselect:
        texts.append(ms.label)
        texts.extend(str(o) for o in ms.options)
    for r in at.radio:
        texts.append(r.label)
        texts.extend(str(o) for o in r.options)
    for e in at.expander:
        texts.append(e.label)
    for t in at.tabs:
        texts.append(t.label)
    for df_el in at.dataframe:
        df = df_el.value
        texts.extend(str(c) for c in df.columns)
        for val in df.to_numpy().ravel():
            texts.append(str(val))
    for ch in at.get("plotly_chart"):
        spec_str = getattr(ch.proto, "spec", "") or ""
        if spec_str:
            spec = json.loads(spec_str)
            layout = spec.get("layout", {})
            if isinstance(layout.get("title"), dict):
                texts.append(str(layout["title"].get("text", "")))
            for ax in ("xaxis", "yaxis"):
                if isinstance(layout.get(ax), dict) and isinstance(layout[ax].get("title"), dict):
                    texts.append(str(layout[ax]["title"].get("text", "")))
    return texts


def _assert_clean_demo_ui(at: AppTest) -> None:
    visible = _collect_visible_demo_strings(at)
    for text in visible:
        for dash in FORBIDDEN_DASHES:
            assert dash not in text, f"Forbidden dash {dash!r} found in visible demo UI: {text!r}"
        assert not UUID_RE.search(text), f"UUID leaked in visible demo UI: {text!r}"
        low = text.lower()
        for pat in FORBIDDEN_PATHS + FORBIDDEN_TERMS:
            assert pat not in low, f"Forbidden path/term {pat!r} found in visible demo UI: {text!r}"


def test_public_demo_renders_with_zero_data_dir_and_disclaimer(tmp_path: Path) -> None:
    app_path = _copy_repo_without_data(tmp_path / "demo_no_data")
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Demo AppTest exception without data/: {at.exception}"

    assert [t.value for t in at.title] == ["AI Network IDS Demo"]
    assert [i.value for i in at.info] == ["Demo on sample network data. Not live monitoring and not a benchmark."]
    assert len(at.warning) == 0

    assert len(at.sidebar.button) == 0
    assert len(at.sidebar) == 0
    main_btn_map = {b.key: b.label for b in at.main.button}
    assert main_btn_map.get("btn_run_demo_replay") == "Run demo"
    assert main_btn_map.get("btn_clear_replay_alerts") == "Clear"

    sb_labels = [s.label for s in at.selectbox]
    assert "Input Mode" not in sb_labels
    assert len(at.file_uploader) == 0
    assert not (tmp_path / "demo_no_data" / "data").exists()

    assert [m.label for m in at.metric] == ["Flows analysed", "Incidents", "Unknown anomalies"]
    assert [t.label for t in at.tabs] == ["Alerts", "Analytics", "Benchmarks"]

    assert [ms.label for ms in at.multiselect] == ["Severity", "Detected by", "Attack"]
    alert_df = at.dataframe[0].value
    assert list(alert_df.columns) == ["time", "attack", "severity", "source", "destination", "flows", "detected by"]
    assert "incident_id" not in alert_df.columns

    sb = at.selectbox[0]
    assert sb.label == "Select alert"
    assert len(sb.options) > 0
    assert all(opt.startswith("#") and " -> " in opt for opt in sb.options)
    md_text = "\n".join(m.value for m in at.markdown)
    for section in ("What happened", "Why flagged", "What to do"):
        assert section in md_text

    raw_expanders = [e for e in at.expander if e.label == "Raw JSON"]
    assert len(raw_expanders) == 1
    assert raw_expanders[0].proto.expanded is False
    assert len(at.json) == 1

    _assert_clean_demo_ui(at)

    assert any(b.label == "Flag as False Alarm" for b in at.button)
    assert len(at.get("download_button")) == 1

    at.button(key="btn_run_demo_replay").click().run()
    assert not at.exception
    assert any("analysed" in s.value.lower() for s in at.success)
    _assert_clean_demo_ui(at)
    assert not (tmp_path / "demo_no_data" / "data").exists()

    anom_inc = next(c for c in at.session_state["demo_incidents"] if int(c["what"]["detection_layer"]) == 3)
    at.selectbox[0].set_value(anom_inc["incident_id"]).run()
    assert not at.exception
    _assert_clean_demo_ui(at)


def test_public_demo_per_visitor_session_isolation(tmp_path: Path) -> None:
    app_path = _copy_repo_without_data(tmp_path / "demo_iso")
    demo_root = tmp_path / "demo_iso"

    at_a = AppTest.from_file(str(app_path), default_timeout=45)
    at_b = AppTest.from_file(str(app_path), default_timeout=45)

    at_a.run()
    at_b.run()
    assert not at_a.exception and not at_b.exception
    assert len(at_a.dataframe) > 0 and len(at_b.dataframe) > 0

    at_a.button(key="btn_flag_false_alarm").click().run()
    assert not at_a.exception
    assert not (demo_root / "data").exists()
    assert any("false alarm" in s.value.lower() for s in at_a.success)
    at_a.run()
    assert at_a.button(key="btn_flag_false_alarm").disabled is True
    assert at_b.button(key="btn_flag_false_alarm").disabled is False

    at_a.button(key="btn_clear_replay_alerts").click().run()
    assert not at_a.exception
    assert any("no alerts to display. click run demo to analyse sample traffic." in i.value.lower() for i in at_a.info)
    _assert_clean_demo_ui(at_a)
    at_b.run()
    assert not at_b.exception
    assert not any("no alerts to display" in i.value.lower() for i in at_b.info)
    assert not (demo_root / "data").exists()


def test_public_demo_source_has_no_secrets_uploader_webhooks_or_live_capture() -> None:
    sa_txt = (PROJ_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    dash_txt = (PROJ_ROOT / "src" / "dashboard.py").read_text(encoding="utf-8")
    assert "st.secrets" not in sa_txt and "st.secrets" not in dash_txt
    assert "file_uploader" not in sa_txt and "file_uploader" not in dash_txt
    assert "webhook" not in sa_txt.lower() and "telegram" not in sa_txt.lower()
    assert "run_live" not in sa_txt and "AsyncSniffer" not in sa_txt
    for dash in FORBIDDEN_DASHES:
        assert dash not in sa_txt
    demo_src = dash_txt.split("def _render_demo_alert_details")[1].split("def _render_tab_alerts")[0]
    demo_entry_src = dash_txt.split("def render_public_demo")[1].split("def render_dashboard")[0]
    for section in (demo_src, demo_entry_src):
        for dash in FORBIDDEN_DASHES:
            assert dash not in section
    assert 'st.expander("Raw JSON", expanded=False)' in dash_txt
