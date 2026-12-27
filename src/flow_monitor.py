# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Unified flow monitor CLI supporting replay, live capture, and calibration."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import signal
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data_pipeline import (
    BASE_FIELDS,
    FEATURE_ORDER,
    _compute_features_arrays,
    _fast_ipv4_mask,
    _fast_protocol_series,
    _parse_base_fields_mask_and_arrays,
)
from src.feature_extractor import FinishedFlow, FlowExtractor, PacketInfo, parse_scapy_packet
from src.incident_engine import IncidentEngine
from src.layer2_supervised import ensure_float32_features
from src.layer3_zeroday import (
    compute_anomaly_scores,
    compute_medians_and_iqrs,
    load_layer3_artifact,
)


def _resolve_root_and_cfg(config_path: str | Path, project_root: str | Path | None) -> tuple[Path, Path, dict[str, Any]]:
    cfg_p = Path(config_path)
    root = Path(project_root).resolve() if project_root is not None else (
        cfg_p.resolve().parent.parent if cfg_p.resolve().parent.name == "configs" else cfg_p.resolve().parent
    )
    resolved_cfg = cfg_p if cfg_p.is_absolute() else (root / cfg_p)
    cfg = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))
    return root, resolved_cfg, cfg


def run_replay(
    *,
    input_csv: str | Path,
    output_jsonl: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
    project_root: str | Path | None = None,
    overwrite_output: bool = True,
    in_memory_only: bool = False,
) -> dict[str, Any]:
    """Run deterministic chronological CSV replay through Layer 1, 2, 3 and IncidentEngine."""
    t0 = time.perf_counter()
    root, resolved_cfg, cfg = _resolve_root_and_cfg(config_path, project_root)

    cols_path = root / cfg["paths"]["columns_config"]
    cols_cfg = yaml.safe_load(cols_path.read_text(encoding="utf-8"))
    base_map: dict[str, str] = cols_cfg["base_fields"]
    meta_map: dict[str, str] = cols_cfg["metadata"]

    in_path = Path(input_csv)
    if not in_path.is_absolute():
        in_path = root / in_path
    if not in_path.exists():
        raise FileNotFoundError(f"Replay CSV not found: {in_path}")

    out_path: Path | None = None
    if not in_memory_only:
        out_path = Path(output_jsonl) if output_jsonl is not None else (root / cfg["paths"]["alerts_replay"])
        if not out_path.is_absolute():
            out_path = root / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite_output and out_path.exists():
            out_path.unlink()

    df = pd.read_csv(in_path, low_memory=False)
    raw_rows = len(df)

    base_csv_cols = [base_map[f] for f in BASE_FIELDS]
    meta_csv_cols = [
        meta_map["src_ip"],
        meta_map["src_port"],
        meta_map["dst_ip"],
        meta_map["dst_port"],
        meta_map["protocol"],
        meta_map["timestamp"],
    ]
    missing = [c for c in (*base_csv_cols, *meta_csv_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"Replay CSV missing required columns: {missing}")

    norm_proto = _fast_protocol_series(df[meta_map["protocol"]])
    proto_ok = norm_proto.isin({"TCP", "UDP"}).to_numpy()
    df = df.loc[proto_ok].reset_index(drop=True)
    df[meta_map["protocol"]] = norm_proto.loc[proto_ok].reset_index(drop=True)

    ipv4_ok = _fast_ipv4_mask(df[meta_map["src_ip"]]) & _fast_ipv4_mask(df[meta_map["dst_ip"]])
    df = df.loc[ipv4_ok].reset_index(drop=True)

    base_ok, base_arrs = _parse_base_fields_mask_and_arrays(df, base_map)
    df = df.loc[base_ok].reset_index(drop=True)
    base_arrs = [a[base_ok] for a in base_arrs]

    feats_f32 = _compute_features_arrays(*base_arrs, raise_on_nonfinite=False)
    fin_ok = np.all(np.isfinite(feats_f32), axis=1)
    df = df.loc[fin_ok].reset_index(drop=True)
    feats_f32 = feats_f32[fin_ok]

    ts_col = meta_map["timestamp"]
    df["_sort_ts"] = pd.to_datetime(df[ts_col], format="mixed")
    df["_orig_pos"] = np.arange(len(df), dtype=np.int64)
    sort_cols = ["_sort_ts", "row_id"] if "row_id" in df.columns else ["_sort_ts", "_orig_pos"]
    order = df.sort_values(sort_cols, kind="mergesort").index.to_numpy()

    df_sorted = df.iloc[order].drop(columns=["_sort_ts", "_orig_pos"]).reset_index(drop=True)
    feats_sorted = feats_f32[order]
    X_df = pd.DataFrame({col: feats_sorted[:, i] for i, col in enumerate(FEATURE_ORDER)})

    engine = IncidentEngine.from_config(
        mode="replay",
        config_path=resolved_cfg,
        project_root=root,
        output_path=out_path,
        in_memory_only=in_memory_only,
    )
    stats = engine.process_replay_batch(
        X_df,
        df_sorted,
        src_ip_col=meta_map["src_ip"],
        src_port_col=meta_map["src_port"],
        dst_ip_col=meta_map["dst_ip"],
        dst_port_col=meta_map["dst_port"],
        protocol_col=meta_map["protocol"],
        timestamp_col=ts_col,
    )
    elapsed_sec = time.perf_counter() - t0
    valid_flows = len(df_sorted)
    mean_latency_ms = (elapsed_sec * 1000.0 / valid_flows) if valid_flows > 0 else 0.0

    summary = {
        "mode": "replay",
        "input_csv": str(in_path),
        "output_jsonl": str(out_path) if out_path is not None else None,
        "raw_rows": int(raw_rows),
        "valid_flows": int(valid_flows),
        "dropped_flows": int(raw_rows - valid_flows),
        "elapsed_sec": round(elapsed_sec, 4),
        "mean_latency_ms": round(mean_latency_ms, 4),
        **stats,
    }
    if out_path is not None:
        stats_path = out_path.with_suffix(".stats.json")
        stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        summary["incidents"] = engine.latest_in_memory_incidents()
    return summary


class LivePacketProcessor:
    """In-memory live packet -> flow -> L1/L2/L3 -> IncidentEngine processor (zero packets written to disk)."""

    def __init__(
        self,
        *,
        engine: IncidentEngine,
        extractor: FlowExtractor,
    ) -> None:
        self.engine = engine
        self.extractor = extractor
        self.processed_packets: int = 0
        self.ignored_packets: int = 0
        self.dropped_packets: int = 0
        self._flow_latencies_ms: list[float] = []

    def process_packet_info(self, pinfo: PacketInfo) -> dict[str, Any]:
        """Process one PacketInfo completely in memory."""
        self.processed_packets += 1
        ts_sec = pinfo.timestamp_us / 1_000_000.0

        l1_pkt_match = self.engine.l1_engine.evaluate_packet(
            src_ip=pinfo.src_ip,
            dst_ip=pinfo.dst_ip,
            dst_port=pinfo.dst_port,
            protocol=pinfo.protocol,
            tcp_flags=pinfo.tcp_flags if pinfo.protocol == "TCP" else None,
            timestamp_sec=ts_sec,
            mode="live",
            check_port_spread=True,
        )
        if l1_pkt_match is not None:
            self.engine.process_packet_l1_alert(
                l1_match=l1_pkt_match,
                src_ip=pinfo.src_ip,
                src_port=pinfo.src_port,
                dst_ip=pinfo.dst_ip,
                dst_port=pinfo.dst_port,
                protocol=pinfo.protocol,
                timestamp=ts_sec,
                server_name=pinfo.server_name,
            )

        finished = self.extractor.process_packet(pinfo)
        for flow in finished:
            self._score_finished_flow(flow)

        return {"finished_flows": len(finished), "l1_packet_alert": l1_pkt_match is not None}

    def process_scapy_packet(self, pkt: Any) -> bool:
        pinfo = parse_scapy_packet(pkt)
        if pinfo is None:
            self.ignored_packets += 1
            return False
        self.process_packet_info(pinfo)
        return True

    def _score_finished_flow(self, flow: FinishedFlow) -> None:
        t0 = time.perf_counter()
        feat_vec = flow.to_features()
        r1_match = self.engine.l1_engine._check_r1(flow.src_ip, "live")
        if r1_match is None:
            x_df = ensure_float32_features(feat_vec.reshape(1, -1), schema_path=self.engine.schema_path)
            proba = self.engine.l2_model.predict_proba(x_df)
            from src.layer2_supervised import CLASSES, apply_decision_rule

            pred_idx_arr, max_prob_arr, alert_arr = apply_decision_rule(
                proba, threshold=self.engine.l2_threshold, classes=CLASSES
            )
            self.engine.stats["flows_processed"] += 1
            self.engine._arbitrate_and_emit(
                l1_match=None,
                l2_pred_idx=int(pred_idx_arr[0]),
                l2_prob=float(max_prob_arr[0]),
                l2_alert=bool(alert_arr[0]),
                x_row_df=x_df,
                l3_score=None,
                src_ip=flow.src_ip,
                src_port=flow.src_port,
                dst_ip=flow.dst_ip,
                dst_port=flow.dst_port,
                protocol=flow.protocol,
                ts_str=flow.first_seen_iso,
                flow_start_sec=flow.flow_start_us / 1_000_000.0,
                duration_us=float(flow.duration_us),
                server_name=flow.server_name,
            )
        else:
            self.engine.process_flow(
                features_row=feat_vec,
                src_ip=flow.src_ip,
                src_port=flow.src_port,
                dst_ip=flow.dst_ip,
                dst_port=flow.dst_port,
                protocol=flow.protocol,
                timestamp=flow.first_seen_iso,
                duration_us=float(flow.duration_us),
                pre_l1_match=r1_match,
                server_name=flow.server_name,
            )
        self._flow_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    def poll_maintenance(self, now_sec: float | None = None) -> None:
        ts = now_sec if now_sec is not None else time.time()
        expired = self.extractor.expire_timeouts(int(round(ts * 1_000_000.0)))
        for flow in expired:
            self._score_finished_flow(flow)
        self.engine.flush_expired(ts)

    def shutdown(self) -> dict[str, Any]:
        for flow in self.extractor.flush_all():
            self._score_finished_flow(flow)
        self.engine.close()
        mean_lat = float(np.mean(self._flow_latencies_ms)) if self._flow_latencies_ms else 0.0
        return {
            "processed_packets": int(self.processed_packets),
            "ignored_packets": int(self.ignored_packets),
            "dropped_packets": int(self.dropped_packets),
            "evicted_flows": int(self.extractor.evicted_count),
            "timed_out_flows": int(self.extractor.timed_out_count),
            "terminated_flows": int(self.extractor.terminated_count),
            "mean_latency_ms": round(mean_lat, 4),
            **self.engine.stats,
        }


def run_live(
    *,
    interface: str = "lo",
    duration_sec: float | None = None,
    output_jsonl: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
    project_root: str | Path | None = None,
    max_queue_size: int = 50000,
) -> dict[str, Any]:
    """Run live Scapy AsyncSniffer (store=False, ip and (tcp or udp)), zero packets written to disk."""
    import scapy.layers.l2
    import scapy.layers.inet
    from scapy.sendrecv import AsyncSniffer

    root, resolved_cfg, cfg = _resolve_root_and_cfg(config_path, project_root)
    ext_cfg = cfg.get("extractor", {})
    flow_timeout_sec = float(ext_cfg.get("flow_timeout_sec", 120.0))
    max_flows = int(ext_cfg.get("max_flows", 100000))

    out_path = Path(output_jsonl) if output_jsonl is not None else (root / cfg["paths"]["alerts_live"])
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    engine = IncidentEngine.from_config(
        mode="live",
        config_path=resolved_cfg,
        project_root=root,
        output_path=out_path,
    )
    extractor = FlowExtractor(flow_timeout_sec=flow_timeout_sec, max_flows=max_flows)
    processor = LivePacketProcessor(engine=engine, extractor=extractor)

    pkt_queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue_size)

    def _on_pkt(pkt: Any) -> None:
        try:
            pkt_queue.put_nowait(pkt)
        except queue.Full:
            processor.dropped_packets += 1

    stop_requested = False

    def _sig_handler(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)
    except ValueError:
        pass

    sniffer = AsyncSniffer(
        iface=interface,
        filter="ip and (tcp or udp)",
        store=False,
        prn=_on_pkt,
    )
    sniffer.start()
    t_start = time.monotonic()
    last_maint = t_start
    try:
        while not stop_requested:
            if duration_sec is not None and (time.monotonic() - t_start) >= float(duration_sec):
                break
            try:
                pkt = pkt_queue.get(timeout=0.1)
                processor.process_scapy_packet(pkt)
            except queue.Empty:
                pass
            now_m = time.monotonic()
            if (now_m - last_maint) >= 1.0:
                processor.poll_maintenance(time.time())
                last_maint = now_m
    finally:
        if getattr(sniffer, "running", False):
            sniffer.stop()
        while not pkt_queue.empty():
            try:
                processor.process_scapy_packet(pkt_queue.get_nowait())
            except queue.Empty:
                break
        try:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
        except ValueError:
            pass

    stats = processor.shutdown()
    summary = {
        "mode": "live",
        "interface": interface,
        "output_jsonl": str(out_path),
        "elapsed_sec": round(time.monotonic() - t_start, 4),
        "packets_written_to_disk": 0,
        **stats,
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def calibrate_from_features(
    clean_features: pd.DataFrame | np.ndarray,
    *,
    config_path: str | Path = "configs/config.yaml",
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
    min_clean_flows: int | None = None,
    target_fpr: float | None = None,
) -> dict[str, Any]:
    """Calibrate selectable local Layer 3 threshold + optional medians/IQRs from >= 1000 clean flows.

    Keeps the 2017 IsolationForest fixed (no retraining). Refuses if fewer than min_clean_flows.
    """
    root, _, cfg = _resolve_root_and_cfg(config_path, project_root)
    cal_cfg = cfg.get("calibration", {})
    req_min = int(min_clean_flows if min_clean_flows is not None else cal_cfg.get("min_clean_flows", 1000))
    fpr = float(target_fpr if target_fpr is not None else cal_cfg.get("target_fpr", 0.02))

    schema_path = root / cfg["paths"]["feature_schema"]
    X_clean = ensure_float32_features(clean_features, schema_path=schema_path)
    if len(X_clean) < req_min:
        raise ValueError(
            f"Calibration refused: at least {req_min} clean flows are required, got {len(X_clean)}."
        )

    l3_path = root / cfg["paths"]["layer3_model"]
    l3_bundle, _ = load_layer3_artifact(l3_path, schema_path=schema_path)
    l3_model = l3_bundle["model"]

    scores = compute_anomaly_scores(l3_model, X_clean, schema_path=schema_path)
    local_threshold = float(np.quantile(scores, 1.0 - fpr))
    actual_fpr = float(np.mean(scores >= local_threshold))
    medians, raw_iqrs, eff_iqrs = compute_medians_and_iqrs(X_clean, schema_path=schema_path)

    out_p = Path(output_path) if output_path is not None else (
        root / cal_cfg.get("local_calibration_path", "data/layer3_calibration.json")
    )
    if not out_p.is_absolute():
        out_p = root / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clean_flow_count": int(len(X_clean)),
        "min_clean_flows_required": req_min,
        "target_fpr": fpr,
        "actual_clean_fpr": actual_fpr,
        "threshold_2017_reference": float(l3_bundle["threshold_2017"]),
        "local_threshold": local_threshold,
        "local_medians": medians,
        "local_raw_iqrs": raw_iqrs,
        "local_effective_iqrs": eff_iqrs,
        "isolation_forest_retrained": False,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def run_calibrate_live(
    *,
    interface: str = "lo",
    duration_sec: float = 60.0,
    config_path: str | Path = "configs/config.yaml",
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture clean live traffic in memory on interface for duration_sec and calibrate Layer 3 threshold."""
    import scapy.layers.l2
    import scapy.layers.inet
    from scapy.sendrecv import AsyncSniffer

    root, _, cfg = _resolve_root_and_cfg(config_path, project_root)
    ext_cfg = cfg.get("extractor", {})
    extractor = FlowExtractor(
        flow_timeout_sec=float(ext_cfg.get("flow_timeout_sec", 120.0)),
        max_flows=int(ext_cfg.get("max_flows", 100000)),
    )
    pkt_queue: queue.Queue[Any] = queue.Queue(maxsize=50000)

    def _on_pkt(pkt: Any) -> None:
        try:
            pkt_queue.put_nowait(pkt)
        except queue.Full:
            pass

    sniffer = AsyncSniffer(iface=interface, filter="ip and (tcp or udp)", store=False, prn=_on_pkt)
    sniffer.start()
    t0 = time.monotonic()
    feature_rows: list[np.ndarray] = []
    try:
        while (time.monotonic() - t0) < float(duration_sec):
            try:
                pkt = pkt_queue.get(timeout=0.1)
                pinfo = parse_scapy_packet(pkt)
                if pinfo is not None:
                    for flow in extractor.process_packet(pinfo):
                        feature_rows.append(flow.to_features())
            except queue.Empty:
                pass
    finally:
        if getattr(sniffer, "running", False):
            sniffer.stop()
        while not pkt_queue.empty():
            pinfo = parse_scapy_packet(pkt_queue.get_nowait())
            if pinfo is not None:
                for flow in extractor.process_packet(pinfo):
                    feature_rows.append(flow.to_features())
        for flow in extractor.flush_all():
            feature_rows.append(flow.to_features())

    if not feature_rows:
        arr = np.empty((0, len(FEATURE_ORDER)), dtype=np.float32)
    else:
        arr = np.vstack(feature_rows).astype(np.float32)

    return calibrate_from_features(
        arr,
        config_path=config_path,
        project_root=root,
        output_path=output_path,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid AI Network IDS Flow Monitor")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("replay", help="Replay a CIC-format CSV chronologically")
    p_rep.add_argument("--input", required=True, help="Path to input CSV")
    p_rep.add_argument("--output", default=None, help="Output JSONL path (default from config.yaml)")
    p_rep.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    p_rep.add_argument("--append", action="store_true", help="Append to existing output JSONL instead of overwriting")

    p_live = sub.add_parser("live", help="Live packet capture with Scapy AsyncSniffer")
    p_live.add_argument("--interface", default="lo", help="Network interface to sniff (e.g., eth0, lo)")
    p_live.add_argument("--duration", type=float, default=None, help="Optional capture duration in seconds")
    p_live.add_argument("--output", default=None, help="Output JSONL path (default from config.yaml)")
    p_live.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")

    p_cal = sub.add_parser("calibrate", help="Calibrate local Layer 3 threshold from >= 1000 clean live flows")
    p_cal.add_argument("--interface", default="lo", help="Network interface to sniff")
    p_cal.add_argument("--duration", type=float, default=60.0, help="Capture duration in seconds")
    p_cal.add_argument("--output", default=None, help="Calibration JSON output path")
    p_cal.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "replay":
        summary = run_replay(
            input_csv=args.input,
            output_jsonl=args.output,
            config_path=args.config,
            overwrite_output=not args.append,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "live":
        summary = run_live(
            interface=args.interface,
            duration_sec=args.duration,
            output_jsonl=args.output,
            config_path=args.config,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "calibrate":
        try:
            payload = run_calibrate_live(
                interface=args.interface,
                duration_sec=args.duration,
                config_path=args.config,
                output_path=args.output,
            )
            print(json.dumps(payload, indent=2))
            return 0
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
