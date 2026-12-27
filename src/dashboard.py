# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Streamlit Dashboard for Explainable Hybrid AI Network IDS.

Local/self-hosted mode binds strictly to 127.0.0.1:8501:
  streamlit run src/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.flow_monitor import run_replay
from src.incident_engine import (
    append_false_alarm_feedback,
    incident_card_to_markdown,
    md_code_span,
    md_safe_inline,
)

_LAYER_DISPLAY = {1: "Rule", 2: "Model", 3: "Anomaly"}
_BENCH_LAYER_LABELS = {
    "layer1": "Rules",
    "layer2": "Supervised model",
    "layer3_standalone": "Anomaly detector",
    "layers_1_plus_2": "Rules + Model",
    "full_pipeline": "Full pipeline",
}
_BENCH_MODEL_LABELS = {
    "rf_depth_20": "Random Forest",
    "xgb_depth_10_est_300": "XGBoost",
    "rf_depth_20_onnx": "Random Forest (ONNX)",
}


def load_config(project_root: Path = PROJ_ROOT) -> dict[str, Any]:
    cfg_path = project_root / "configs" / "config.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_latest_incidents(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load JSONL incident cards keeping ONLY the latest record per incident_id."""
    if not jsonl_path.exists():
        return []
    latest_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        card = json.loads(line)
        inc_id = str(card["incident_id"])
        if inc_id not in latest_by_id:
            order.append(inc_id)
        latest_by_id[inc_id] = card
    return [latest_by_id[inc_id] for inc_id in order]


def load_stats(jsonl_path: Path) -> dict[str, Any]:
    stats_path = jsonl_path.with_suffix(".stats.json")
    if not stats_path.exists():
        return {}
    return json.loads(stats_path.read_text(encoding="utf-8"))


def incidents_to_dataframe(incidents: list[dict[str, Any]]) -> pd.DataFrame:
    cols = [
        "incident_id",
        "first_seen",
        "last_seen",
        "duration_sec",
        "flow_count",
        "attack_type",
        "mitre_attack",
        "severity",
        "detection_layer",
        "confidence",
        "suppressed",
        "src_ip",
        "src_port",
        "dst_ip",
        "dst_port",
        "protocol",
        "server_name",
    ]
    if not incidents:
        return pd.DataFrame(columns=cols)
    rows = []
    for c in incidents:
        what = c.get("what", {})
        when = c.get("when", {})
        where = c.get("where", {})
        rows.append(
            {
                "incident_id": c.get("incident_id", ""),
                "first_seen": when.get("first_seen", ""),
                "last_seen": when.get("last_seen", ""),
                "duration_sec": float(when.get("duration_sec", 0.0)),
                "flow_count": int(when.get("flow_count", 1)),
                "attack_type": what.get("attack_type", ""),
                "mitre_attack": c.get("mitre_attack"),
                "severity": what.get("severity", ""),
                "detection_layer": int(what.get("detection_layer", 0)),
                "confidence": what.get("confidence"),
                "suppressed": bool(c.get("suppressed", False)),
                "src_ip": where.get("src_ip", ""),
                "src_port": where.get("src_port"),
                "dst_ip": where.get("dst_ip", ""),
                "dst_port": where.get("dst_port"),
                "protocol": where.get("protocol", ""),
                "server_name": where.get("server_name"),
            }
        )
    return pd.DataFrame(rows)


def _render_shap_chart(top_shap: list[dict[str, Any]], *, public_demo: bool = False) -> go.Figure:
    df_s = pd.DataFrame(top_shap)
    colors = ["#d62728" if float(v) > 0 else "#1f77b4" for v in df_s["impact"]]
    if public_demo:
        text_vals = [
            f"val={r['value']:.4g} ({'increases risk' if str(r['direction']) == 'increases_risk' else 'decreases risk'})"
            for _, r in df_s.iterrows()
        ]
        title = "Top Feature Contributions"
        xaxis_title = "Feature Impact"
    else:
        text_vals = [f"val={r['value']:.4g} ({r['direction']})" for _, r in df_s.iterrows()]
        title = "Top SHAP Feature Contributions (Layer 2 Alert)"
        xaxis_title = "SHAP Impact"
    fig = go.Figure(
        go.Bar(
            x=df_s["impact"],
            y=df_s["feature"],
            orientation="h",
            marker_color=colors,
            text=text_vals,
            textposition="auto",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="Feature",
        yaxis={"autorange": "reversed"},
        height=300,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
    )
    return fig


def _render_demo_alert_details(card: dict[str, Any], selected_idx: int) -> None:
    st.subheader("Alert Details")

    act_c1, act_c2 = st.columns(2)
    with act_c1:
        st.download_button(
            "Export Markdown Report",
            data=incident_card_to_markdown(card),
            file_name=f"alert_report_{selected_idx}.md",
            mime="text/markdown",
            key=f"btn_export_md_{card['incident_id']}",
        )
    with act_c2:
        fa_state_key = "demo_false_alarms"
        if fa_state_key not in st.session_state:
            st.session_state[fa_state_key] = {}
        already_flagged = str(card["incident_id"]) in st.session_state[fa_state_key]
        if st.button("Flag as False Alarm", key="btn_flag_false_alarm", disabled=already_flagged):
            st.session_state[fa_state_key][str(card["incident_id"])] = {
                "incident_id": str(card["incident_id"]),
                "attack_type": card["what"]["attack_type"],
                "label": "false_alarm",
                "auto_retrain": False,
            }
            st.success("Flagged as false alarm for this visit (in memory only).")
        elif already_flagged:
            st.info("Marked as false alarm.")

    what = card.get("what", {})
    when = card.get("when", {})
    where = card.get("where", {})
    ev = card.get("why_detected_evidence", {})

    layer = int(what.get("detection_layer", 0))
    det_label = _LAYER_DISPLAY.get(layer, "Unknown")
    conf = what.get("confidence")
    mitre = card.get("mitre_attack")
    why_happened = card.get("why_it_may_have_happened", "")

    src_ip = str(where.get("src_ip", ""))
    src_port = where.get("src_port")
    dst_ip = str(where.get("dst_ip", ""))
    dst_port = where.get("dst_port")
    src_ep = f"{src_ip}:{src_port}" if src_port is not None else src_ip
    dst_ep = f"{dst_ip}:{dst_port}" if dst_port is not None else dst_ip
    proto = str(where.get("protocol", ""))
    srv_name = where.get("server_name")

    st.markdown("#### What happened")
    det_detail = f"{det_label} ({float(conf) * 100:.2f}% confidence)" if (layer == 2 and conf is not None) else det_label
    traffic_line = f"- **Traffic:** {md_code_span(src_ep)} -> {md_code_span(dst_ep)} ({md_safe_inline(proto)})"
    if srv_name:
        traffic_line += f" | Server: {md_code_span(srv_name)}"
    what_lines = [
        f"- **Attack:** {md_safe_inline(what.get('attack_type', ''))} ({md_safe_inline(what.get('severity', ''))})",
        f"- **Detected by:** {md_safe_inline(det_detail)}",
        traffic_line,
        (
            f"- **Time window:** {md_safe_inline(when.get('first_seen', ''))} to {md_safe_inline(when.get('last_seen', ''))} "
            f"({float(when.get('duration_sec', 0.0)):.2f} s, {int(when.get('flow_count', 1))} flows)"
        ),
    ]
    if mitre:
        what_lines.append(f"- **MITRE ATT&CK:** {md_code_span(mitre)}")
    if why_happened:
        what_lines.append(f"- **Possible cause:** {md_safe_inline(why_happened)}")
    st.markdown("\n".join(what_lines))

    st.markdown("#### Why flagged")
    if layer == 2 and "top_shap_features" in ev:
        st.plotly_chart(_render_shap_chart(ev["top_shap_features"], public_demo=True), use_container_width=True)
        shap_rows = [
            {
                "Feature": str(r.get("feature", "")),
                "Value": round(float(r.get("value", 0.0)), 4),
                "Impact": round(float(r.get("impact", 0.0)), 4),
                "Direction": "Increases risk" if str(r.get("direction", "")) == "increases_risk" else "Decreases risk",
            }
            for r in ev["top_shap_features"]
        ]
        st.dataframe(pd.DataFrame(shap_rows), use_container_width=True, hide_index=True)
    elif layer == 3 and "top_deviating_features" in ev:
        st.markdown(
            f"**Anomaly score:** {md_code_span(ev.get('score'))} "
            f"(Threshold: {md_code_span(ev.get('threshold'))}, Percentile: {md_code_span(str(ev.get('anomaly_percentile')) + '%')})"
        )
        dev_rows = [
            {
                "Feature": str(r.get("feature", "")),
                "Observed": round(float(r.get("value", 0.0)), 4),
                "Typical Median": round(float(r.get("benign_median", 0.0)), 4),
                "Typical IQR": round(float(r.get("benign_iqr", 0.0)), 4),
                "Deviation": round(float(r.get("deviation", 0.0)), 2),
            }
            for r in ev["top_deviating_features"]
        ]
        st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, hide_index=True)
    else:
        rule_lines = [
            f"- **Rule:** {md_code_span(ev.get('rule_id', 'Rule match'))}",
            f"- **Observed value:** {md_code_span(ev.get('observed_value', ''))}",
            f"- **Threshold:** {md_code_span(ev.get('threshold', ''))}",
        ]
        details = ev.get("details")
        if isinstance(details, dict) and "window_sec" in details:
            rule_lines.append(f"- **Time window:** {md_code_span(str(details['window_sec']) + ' s')}")
        st.markdown("\n".join(rule_lines))

    st.markdown("#### What to do")
    steps = card.get("next_steps", [])
    if steps:
        st.markdown("\n".join(f"- {md_safe_inline(step)}" for step in steps))

    with st.expander("Raw JSON", expanded=False):
        st.json(card)


def _render_tab_alerts(
    mode: str,
    incidents: list[dict[str, Any]],
    stats: dict[str, Any],
    df_inc: pd.DataFrame,
    *,
    public_demo: bool = False,
    feedback_path: Path | None = None,
) -> None:
    df_active = df_inc[~df_inc["suppressed"]] if not df_inc.empty else df_inc
    suppressed_cards = int(df_inc["suppressed"].sum()) if not df_inc.empty else 0

    flows_total = int(stats.get("flows_processed", stats.get("valid_flows", 0)))
    alerts_total = int(stats.get("alerts_total", df_active["flow_count"].sum() if not df_active.empty else 0))
    unknown_total = int(
        stats.get(
            "unknown_anomalies",
            int(df_active.loc[df_active["attack_type"] == "UNKNOWN", "flow_count"].sum()) if not df_active.empty else 0,
        )
    )

    if public_demo:
        c1, c2, c3 = st.columns(3)
        c1.metric("Flows analysed", f"{flows_total:,}")
        c2.metric("Incidents", f"{len(df_active):,}")
        c3.metric("Unknown anomalies", f"{unknown_total:,}")
    else:
        mean_latency = float(stats.get("mean_latency_ms", 0.0))
        dropped_pkts = int(stats.get("dropped_packets", stats.get("dropped_flows", 0)))
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Flows Processed", f"{flows_total:,}")
        c2.metric("Active Alerts (Cards)", f"{alerts_total:,} ({len(df_active):,})")
        c3.metric("Unknown Anomalies", f"{unknown_total:,}")
        c4.metric("Mean Latency (ms)", f"{mean_latency:.3f}")
        c5.metric("Dropped Packets / Flows", f"{dropped_pkts:,}")

    if not public_demo and suppressed_cards > 0:
        st.caption(f"Allowlist-suppressed cards (logged to JSONL, excluded from active counts): {suppressed_cards}")

    if df_inc.empty:
        if public_demo:
            st.info("No alerts to display. Click Run demo to analyse sample traffic.")
        else:
            st.info(f"No incident cards recorded yet for `{mode}` mode.")
        return

    show_suppressed = False
    if not public_demo and suppressed_cards > 0:
        show_suppressed = st.checkbox("Show allowlist-suppressed incidents", value=False, key="chk_show_suppressed")

    df_view = df_inc if show_suppressed else df_active
    if df_view.empty:
        if public_demo:
            st.info("No alerts to display. Click Run demo to analyse sample traffic.")
        else:
            st.info("All recorded alerts are suppressed by allowlist rules.")
        return

    if public_demo:
        f1, f2, f3 = st.columns(3)
        sev_opts = sorted(df_view["severity"].unique().tolist())
        present_layers = set(int(x) for x in df_view["detection_layer"].unique().tolist())
        det_opts = [_LAYER_DISPLAY[k] for k in (1, 2, 3) if k in present_layers]
        cls_opts = sorted(df_view["attack_type"].unique().tolist())

        sel_sev = f1.multiselect("Severity", sev_opts, default=sev_opts, key="flt_sev")
        sel_det = f2.multiselect("Detected by", det_opts, default=det_opts, key="flt_det")
        sel_cls = f3.multiselect("Attack", cls_opts, default=cls_opts, key="flt_cls")

        filtered = df_view[
            df_view["severity"].isin(sel_sev)
            & df_view["detection_layer"].map(lambda l: _LAYER_DISPLAY.get(int(l), "Unknown")).isin(sel_det)
            & df_view["attack_type"].isin(sel_cls)
        ]

        st.subheader(f"Alerts ({len(filtered)})")
        df_table = pd.DataFrame(
            {
                "time": filtered["first_seen"],
                "attack": filtered["attack_type"],
                "severity": filtered["severity"],
                "source": filtered["src_ip"],
                "destination": filtered["dst_ip"],
                "flows": filtered["flow_count"],
                "detected by": filtered["detection_layer"].map(lambda l: _LAYER_DISPLAY.get(int(l), "Unknown")),
            }
        )
        st.dataframe(df_table, use_container_width=True, hide_index=True)

        if filtered.empty:
            st.info("No alerts match the selected filters.")
            return

        id_options = filtered["incident_id"].tolist()
        idx_map: dict[str, int] = {}
        label_map: dict[str, str] = {}
        for idx, (_, row) in enumerate(filtered.iterrows(), start=1):
            iid = str(row["incident_id"])
            idx_map[iid] = idx
            label_map[iid] = (
                f"#{idx} | {row['attack_type']} | {row['src_ip']} -> {row['dst_ip']} | {int(row['flow_count'])} flows"
            )

        selected_id = st.selectbox(
            "Select alert",
            options=id_options,
            format_func=lambda iid: label_map.get(str(iid), ""),
            key="sel_incident_card",
        )
        card = next(c for c in incidents if str(c["incident_id"]) == str(selected_id))
        _render_demo_alert_details(card, idx_map[str(selected_id)])
        return

    f1, f2, f3 = st.columns(3)
    sev_opts = sorted(df_view["severity"].unique().tolist())
    layer_opts = sorted(df_view["detection_layer"].unique().tolist())
    cls_opts = sorted(df_view["attack_type"].unique().tolist())

    sel_sev = f1.multiselect("Filter Severity", sev_opts, default=sev_opts, key="flt_sev")
    sel_layer = f2.multiselect("Filter Detection Layer", layer_opts, default=layer_opts, key="flt_layer")
    sel_cls = f3.multiselect("Filter Attack Class", cls_opts, default=cls_opts, key="flt_cls")

    filtered = df_view[
        df_view["severity"].isin(sel_sev)
        & df_view["detection_layer"].isin(sel_layer)
        & df_view["attack_type"].isin(sel_cls)
    ]

    st.subheader(f"Alert Table ({len(filtered)} incidents, latest record per incident_id)")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    if filtered.empty:
        st.info("No incidents match the selected filters.")
        return

    id_options = filtered["incident_id"].tolist()
    selected_id = st.selectbox(
        "Inspect Incident Card",
        options=id_options,
        format_func=lambda iid: (
            f"{iid[:8]}... | "
            f"{filtered.loc[filtered['incident_id'] == iid, 'attack_type'].iloc[0]} | "
            f"MITRE={filtered.loc[filtered['incident_id'] == iid, 'mitre_attack'].iloc[0] or 'None'} | "
            f"L{filtered.loc[filtered['incident_id'] == iid, 'detection_layer'].iloc[0]} | "
            f"flows={filtered.loc[filtered['incident_id'] == iid, 'flow_count'].iloc[0]}"
        ),
        key="sel_incident_card",
    )

    card = next(c for c in incidents if str(c["incident_id"]) == str(selected_id))
    st.subheader("Incident Card Details")
    mitre_tag = card.get("mitre_attack") or "None"
    suppressed_flag = bool(card.get("suppressed", False))
    st.caption(f"MITRE ATT&CK: `{mitre_tag}` | Suppressed: `{suppressed_flag}`")

    act_c1, act_c2 = st.columns(2)
    with act_c1:
        st.download_button(
            "Export Markdown Report",
            data=incident_card_to_markdown(card),
            file_name=f"incident_{str(card['incident_id'])[:8]}.md",
            mime="text/markdown",
            key=f"btn_export_md_{card['incident_id']}",
        )
    with act_c2:
        fa_state_key = "local_false_alarms"
        if fa_state_key not in st.session_state:
            st.session_state[fa_state_key] = {}
        already_flagged = str(card["incident_id"]) in st.session_state[fa_state_key]
        if st.button("Flag as False Alarm", key="btn_flag_false_alarm", disabled=already_flagged):
            fb_path = feedback_path if feedback_path is not None else (PROJ_ROOT / "data" / "feedback.jsonl")
            rec = append_false_alarm_feedback(card, fb_path, mode=mode)
            st.session_state[fa_state_key][str(card["incident_id"])] = rec
            st.success(f"Recorded false alarm in `{fb_path.name}` (no automatic retraining).")
        elif already_flagged:
            st.info("Marked as false alarm.")

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.json(card)
    with col_right:
        layer = card["what"]["detection_layer"]
        ev = card["why_detected_evidence"]
        if layer == 2 and "top_shap_features" in ev:
            st.plotly_chart(_render_shap_chart(ev["top_shap_features"]), use_container_width=True)
        elif layer == 3 and "top_deviating_features" in ev:
            st.markdown(
                f"**Layer 3 Anomaly Score:** {md_code_span(ev.get('score'))} "
                f"(Threshold: {md_code_span(ev.get('threshold'))}, "
                f"Percentile: {md_code_span(str(ev.get('anomaly_percentile')) + '%')})"
            )
            st.dataframe(pd.DataFrame(ev["top_deviating_features"]), use_container_width=True, hide_index=True)
        else:
            st.markdown(f"**Layer 1 Rule Triggered:** {md_code_span(ev.get('rule_id'))}")
            st.write(ev)


def _render_tab_analytics(df_inc: pd.DataFrame, *, public_demo: bool = False) -> None:
    df_active = df_inc[~df_inc["suppressed"]] if not df_inc.empty else df_inc
    if df_active.empty:
        if public_demo:
            st.info("No alerts to display.")
        else:
            st.info("No active alert data available for analytics yet.")
        return

    if public_demo:
        col_a, col_b = st.columns(2)
        with col_a:
            by_cls = df_active.groupby("attack_type", as_index=False)["flow_count"].sum()
            by_cls = by_cls.rename(columns={"attack_type": "attack", "flow_count": "flows"})
            fig_cls = px.bar(
                by_cls,
                x="attack",
                y="flows",
                color="attack",
                title="Attack Distribution",
                labels={"attack": "Attack", "flows": "Flows"},
            )
            st.plotly_chart(fig_cls, use_container_width=True)

        with col_b:
            by_src = (
                df_active.groupby("src_ip", as_index=False)["flow_count"]
                .sum()
                .sort_values("flow_count", ascending=False)
                .head(10)
                .rename(columns={"src_ip": "source", "flow_count": "flows"})
            )
            fig_src = px.bar(
                by_src,
                x="source",
                y="flows",
                title="Top Sources by Flow Count",
                labels={"source": "Source", "flows": "Flows"},
            )
            st.plotly_chart(fig_src, use_container_width=True)

        df_time = df_active.copy()
        df_time["time"] = pd.to_datetime(df_time["first_seen"], format="mixed", errors="coerce")
        df_time = df_time.dropna(subset=["time"]).sort_values("time")
        if not df_time.empty:
            df_plot = pd.DataFrame(
                {
                    "time": df_time["time"],
                    "attack": df_time["attack_type"],
                    "flows": df_time["flow_count"],
                    "severity": df_time["severity"],
                    "source": df_time["src_ip"],
                    "destination": df_time["dst_ip"],
                    "detected by": df_time["detection_layer"].map(lambda l: _LAYER_DISPLAY.get(int(l), "Unknown")),
                }
            )
            fig_tl = px.scatter(
                df_plot,
                x="time",
                y="attack",
                size="flows",
                color="severity",
                hover_data=["source", "destination", "detected by", "flows"],
                title="Alert Timeline",
                labels={"time": "Time", "attack": "Attack", "flows": "Flows", "severity": "Severity"},
            )
            st.plotly_chart(fig_tl, use_container_width=True)
        return

    col_a, col_b = st.columns(2)
    with col_a:
        by_cls = df_active.groupby("attack_type", as_index=False)["flow_count"].sum()
        fig_cls = px.bar(
            by_cls,
            x="attack_type",
            y="flow_count",
            color="attack_type",
            title="Attack Distribution (Total Triggering Flows)",
        )
        st.plotly_chart(fig_cls, use_container_width=True)

    with col_b:
        by_src = (
            df_active.groupby("src_ip", as_index=False)["flow_count"]
            .sum()
            .sort_values("flow_count", ascending=False)
            .head(10)
        )
        fig_src = px.bar(
            by_src,
            x="src_ip",
            y="flow_count",
            title="Top Source IPs by Flow Count",
        )
        st.plotly_chart(fig_src, use_container_width=True)

    df_time = df_active.copy()
    df_time["parsed_first_seen"] = pd.to_datetime(df_time["first_seen"], format="mixed", errors="coerce")
    df_time = df_time.dropna(subset=["parsed_first_seen"]).sort_values("parsed_first_seen")
    if not df_time.empty:
        fig_tl = px.scatter(
            df_time,
            x="parsed_first_seen",
            y="attack_type",
            size="flow_count",
            color="severity",
            hover_data=["src_ip", "dst_ip", "detection_layer", "flow_count"],
            title="Incident Timeline",
        )
        st.plotly_chart(fig_tl, use_container_width=True)


def _render_tab_benchmarks(benchmark_path: Path, *, public_demo: bool = False) -> None:
    if not benchmark_path.exists():
        if public_demo:
            st.warning("Benchmark results are unavailable.")
        else:
            st.warning(
                f"Benchmark results file not found at `{benchmark_path}`. "
                "Run evaluation (`src/evaluate.py`) to generate `artifacts/benchmark_results.json`."
            )
        return

    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if public_demo:
        threshold = data.get("frozen_config", {}).get("layer2_threshold", 0.99)
        st.caption(f"2017 test split evaluation (strict confidence threshold {threshold}).")
        eval_mode = st.radio(
            "Evaluation Mode",
            options=["per_unique_vector", "weighted_by_original_row_count"],
            format_func=lambda k: "Unique flows" if k == "per_unique_vector" else "All flows (weighted)",
            horizontal=True,
            key="bench_mode_radio",
        )
        rep_group = data.get(eval_mode, {})
        summary_rows = []
        for layer_key in ("layer1", "layer2", "layer3_standalone", "layers_1_plus_2", "full_pipeline"):
            r = rep_group.get(layer_key)
            if not r:
                continue
            summary_rows.append(
                {
                    "Detector": _BENCH_LAYER_LABELS.get(layer_key, layer_key),
                    "Macro-F1": round(float(r["macro_f1_6class"]), 6),
                    "MCC": round(float(r["mcc"]), 6),
                    "Benign FPR (%)": round(float(r["benign_fpr"]) * 100.0, 5),
                    "Unknown on Attacks": int(r["unknown_capture"]["unknown_on_attacks"]),
                }
            )
        st.subheader("Detector Summary")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        full_rep = rep_group.get("full_pipeline", {})
        if "per_class" in full_rep:
            cls_rows = [
                {
                    "Attack Class": c,
                    "Precision": round(float(m["precision"]), 4),
                    "Recall": round(float(m["recall"]), 4),
                    "F1": round(float(m["f1"]), 4),
                    "Support": int(m["support"]),
                }
                for c, m in full_rep["per_class"].items()
            ]
            st.subheader("Full Pipeline Per-Class Metrics")
            st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

        perf = data.get("performance", {})
        if perf:
            perf_rows = []
            for k, v in perf.items():
                if k == "shap_tree_explainer":
                    continue
                perf_rows.append(
                    {
                        "Model": _BENCH_MODEL_LABELS.get(k, k),
                        "Size (MB)": v.get("model_size_mb"),
                        "Single Mean (ms)": v.get("single_flow_mean_latency_ms"),
                        "Single p95 (ms)": v.get("single_flow_p95_latency_ms"),
                        "Single Flows/s": v.get("single_flow_flows_per_sec"),
                        "Batch Flows/s": v.get("batch_flows_per_sec"),
                    }
                )
            st.subheader("Inference Performance")
            st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
            if "shap_tree_explainer" in perf:
                sp = perf["shap_tree_explainer"]
                st.caption(
                    f"Alert explanation timing: {float(sp.get('mean_latency_ms_per_alert', 0.0)):.2f} ms mean "
                    f"({float(sp.get('p95_latency_ms_per_alert', 0.0)):.2f} ms p95) per alert."
                )

        gshap = data.get("global_shap_importance", [])
        if gshap:
            df_g = pd.DataFrame(gshap)
            fig_g = px.bar(
                df_g,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title="Global Feature Importance",
                labels={"mean_abs_shap": "Mean Absolute Impact", "feature": "Feature"},
            )
            fig_g.update_layout(yaxis={"autorange": "reversed"})
            st.plotly_chart(fig_g, use_container_width=True)
        return

    st.caption(
        f"Frozen Layer 2: `{data.get('frozen_config', {}).get('layer2_run_id')}` "
        f"(threshold `{data.get('frozen_config', {}).get('layer2_threshold')}`, very strict)"
    )

    eval_mode = st.radio(
        "Evaluation Reporting Mode",
        options=["per_unique_vector", "weighted_by_original_row_count"],
        format_func=lambda k: "Per Unique Vector (Gate Metric)" if k == "per_unique_vector" else "Weighted by original_row_count",
        horizontal=True,
        key="bench_mode_radio",
    )
    rep_group = data.get(eval_mode, {})
    summary_rows = []
    for layer_key in ("layer1", "layer2", "layer3_standalone", "layers_1_plus_2", "full_pipeline"):
        r = rep_group.get(layer_key)
        if not r:
            continue
        summary_rows.append(
            {
                "layer": layer_key,
                "macro_f1_6class": round(float(r["macro_f1_6class"]), 6),
                "mcc": round(float(r["mcc"]), 6),
                "benign_fpr_pct": round(float(r["benign_fpr"]) * 100.0, 5),
                "unknown_on_attacks": int(r["unknown_capture"]["unknown_on_attacks"]),
            }
        )
    st.subheader("Layer & Pipeline Summary")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    full_rep = rep_group.get("full_pipeline", {})
    if "per_class" in full_rep:
        cls_rows = [{"class": c, **m} for c, m in full_rep["per_class"].items()]
        st.subheader("Full Pipeline Per-Class Metrics")
        st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

    perf = data.get("performance", {})
    if perf:
        perf_rows = []
        for k, v in perf.items():
            if k == "shap_tree_explainer":
                continue
            perf_rows.append(
                {
                    "model": k,
                    "size_mb": v.get("model_size_mb"),
                    "single_mean_ms": v.get("single_flow_mean_latency_ms"),
                    "single_p95_ms": v.get("single_flow_p95_latency_ms"),
                    "single_flows_per_sec": v.get("single_flow_flows_per_sec"),
                    "batch_flows_per_sec": v.get("batch_flows_per_sec"),
                }
            )
        st.subheader("Inference Performance Comparison")
        st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
        if "shap_tree_explainer" in perf:
            st.write("SHAP TreeExplainer (alerts only):", perf["shap_tree_explainer"])

    gshap = data.get("global_shap_importance", [])
    if gshap:
        df_g = pd.DataFrame(gshap)
        fig_g = px.bar(
            df_g,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Global SHAP Feature Importance (Layer 2)",
        )
        fig_g.update_layout(yaxis={"autorange": "reversed"})
        st.plotly_chart(fig_g, use_container_width=True)


def _run_demo_session_replay(project_root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    summary = run_replay(
        input_csv=project_root / paths["sample_replay"],
        config_path=project_root / "configs" / "config.yaml",
        project_root=project_root,
        in_memory_only=True,
    )
    incidents = summary.pop("incidents", [])
    st.session_state["demo_incidents"] = incidents
    st.session_state["demo_stats"] = summary
    st.session_state["demo_initialized"] = True
    return summary


def render_public_demo(project_root: Path = PROJ_ROOT) -> None:
    """Public replay-only Streamlit Community Cloud demo with strict per-visitor isolation."""
    st.set_page_config(page_title="AI Network IDS Demo", layout="wide")
    st.title("AI Network IDS Demo")
    st.info("Demo on sample network data. Not live monitoring and not a benchmark.")

    cfg = load_config(project_root)
    paths = cfg["paths"]

    if not st.session_state.get("demo_initialized", False):
        _run_demo_session_replay(project_root, cfg)

    status_kind: str | None = None
    status_msg: str | None = None
    c_run, c_clr, _ = st.columns([1, 1, 5])
    if c_run.button("Run demo", key="btn_run_demo_replay"):
        summary = _run_demo_session_replay(project_root, cfg)
        st.session_state["demo_false_alarms"] = {}
        status_kind = "success"
        status_msg = f"Analysed {summary['valid_flows']} flows ({summary['alerts_total']} alerts)."
    if c_clr.button("Clear", key="btn_clear_replay_alerts"):
        st.session_state["demo_incidents"] = []
        st.session_state["demo_stats"] = {}
        st.session_state["demo_false_alarms"] = {}
        status_kind = "info"
        status_msg = "Cleared demo alerts."

    if status_kind == "success" and status_msg:
        st.success(status_msg)
    elif status_kind == "info" and status_msg:
        st.info(status_msg)

    incidents = list(st.session_state.get("demo_incidents", []))
    stats = dict(st.session_state.get("demo_stats", {}))
    df_inc = incidents_to_dataframe(incidents)

    tab1, tab2, tab3 = st.tabs(["Alerts", "Analytics", "Benchmarks"])
    with tab1:
        _render_tab_alerts("replay", incidents, stats, df_inc, public_demo=True)
    with tab2:
        _render_tab_analytics(df_inc, public_demo=True)
    with tab3:
        _render_tab_benchmarks(project_root / paths["benchmark_results"], public_demo=True)


def render_dashboard(project_root: Path = PROJ_ROOT, *, public_demo: bool = False) -> None:
    if public_demo:
        render_public_demo(project_root)
        return

    st.set_page_config(page_title="Hybrid AI Network IDS", layout="wide")
    st.title("Explainable Hybrid AI Network IDS")

    cfg = load_config(project_root)
    paths = cfg["paths"]

    with st.sidebar:
        mode = st.selectbox("Input Mode", options=["replay", "live"], index=0, key="ids_mode")
        if mode == "replay":
            st.divider()
            if st.button("Run Demo Replay", key="btn_run_demo_replay"):
                summary = run_replay(
                    input_csv=project_root / paths["sample_replay"],
                    output_jsonl=project_root / paths["alerts_replay"],
                    config_path=project_root / "configs" / "config.yaml",
                    project_root=project_root,
                    overwrite_output=True,
                )
                st.success(f"Replayed {summary['valid_flows']} flows ({summary['alerts_total']} alerts).")
            if st.button("Clear Replay Alerts", key="btn_clear_replay_alerts"):
                rep_log = project_root / paths["alerts_replay"]
                rep_stats = rep_log.with_suffix(".stats.json")
                if rep_log.exists():
                    rep_log.unlink()
                if rep_stats.exists():
                    rep_stats.unlink()
                st.info("Cleared replay alerts.")
        else:
            st.info("Live mode alerts are append-only and cannot be cleared from the dashboard.")

    log_path = project_root / (paths["alerts_replay"] if mode == "replay" else paths["alerts_live"])
    incidents = load_latest_incidents(log_path)
    stats = load_stats(log_path)
    df_inc = incidents_to_dataframe(incidents)
    feedback_path = project_root / paths.get("feedback_log", "data/feedback.jsonl")

    tab1, tab2, tab3 = st.tabs(["Alerts & Incident Cards", "Analytics", "Model Benchmarks & SHAP"])
    with tab1:
        _render_tab_alerts(mode, incidents, stats, df_inc, public_demo=False, feedback_path=feedback_path)
    with tab2:
        _render_tab_analytics(df_inc)
    with tab3:
        _render_tab_benchmarks(project_root / paths["benchmark_results"])


if __name__ == "__main__":
    render_dashboard(PROJ_ROOT)
