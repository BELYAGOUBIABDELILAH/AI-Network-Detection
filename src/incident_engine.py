# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Incident Engine: multi-layer arbitration, SHAP explanation (alerts only), grouping, allowlist, MITRE ATT&CK, Markdown export, and JSONL cards."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd
import shap
import yaml

from src.data_pipeline import FEATURE_ORDER
from src.knowledge_base import KNOWLEDGE_BASE, get_knowledge_entry, get_mitre_attack
from src.layer1_rules import Layer1Match, Layer1RuleEngine
from src.layer2_supervised import (
    BENIGN_CLASS,
    CLASSES,
    apply_decision_rule,
    ensure_float32_features,
    load_model_artifact,
)
from src.layer3_zeroday import (
    compute_anomaly_percentile,
    compute_anomaly_scores,
    load_layer3_artifact,
    resolve_layer3_settings,
    top_deviating_features,
)

VALID_MITRE_TAGS = {None, "T1046", "T1110", "T1498", "T1499", "T1190"}
_ALLOWLIST_MATCH_KEYS = {
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "attack_type",
    "rule_id",
    "server_name",
}


def load_allowlist_rules(allowlist_path: str | Path = "configs/allowlist.yaml") -> list[dict[str, Any]]:
    """Load allowlist rules from YAML. Returns [] if disabled or empty."""
    path = Path(allowlist_path)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = data.get("allowlist", data) if isinstance(data, dict) else {}
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", True)):
        return []
    rules = cfg.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError(f"Invalid allowlist rules in {path}: expected list.")
    return [dict(r) for r in rules if isinstance(r, dict)]


class AllowlistMatcher:
    """Matches alerts against configured allowlist rules (still logged as suppressed=true)."""

    def __init__(self, rules: list[dict[str, Any]] | None = None) -> None:
        self.rules: list[dict[str, Any]] = list(rules or [])

    @classmethod
    def from_yaml(cls, allowlist_path: str | Path = "configs/allowlist.yaml") -> "AllowlistMatcher":
        return cls(load_allowlist_rules(allowlist_path))

    def match(
        self,
        *,
        src_ip: str,
        src_port: int | None,
        dst_ip: str,
        dst_port: int | None,
        protocol: str,
        attack_type: str,
        evidence: dict[str, Any] | None = None,
        server_name: str | None = None,
    ) -> tuple[bool, str | None]:
        rule_id = (evidence or {}).get("rule_id")
        srv = (server_name or "").strip().lower()
        for rule in self.rules:
            match_keys = [k for k in _ALLOWLIST_MATCH_KEYS if rule.get(k) not in (None, "")]
            if not match_keys:
                continue
            matched = True
            for k in match_keys:
                expected = rule[k]
                if k == "src_ip" and str(src_ip) != str(expected).strip():
                    matched = False
                    break
                if k == "dst_ip" and str(dst_ip) != str(expected).strip():
                    matched = False
                    break
                if k == "src_port" and (src_port is None or int(src_port) != int(expected)):
                    matched = False
                    break
                if k == "dst_port" and (dst_port is None or int(dst_port) != int(expected)):
                    matched = False
                    break
                if k == "protocol" and str(protocol).strip().upper() != str(expected).strip().upper():
                    matched = False
                    break
                if k == "attack_type" and str(attack_type).strip().upper() != str(expected).strip().upper():
                    matched = False
                    break
                if k == "rule_id" and str(rule_id or "") != str(expected).strip():
                    matched = False
                    break
                if k == "server_name" and (not srv or srv != str(expected).strip().lower()):
                    matched = False
                    break
            if matched:
                reason = rule.get("reason")
                return True, (str(reason) if reason else "Matched allowlist rule")
        return False, None


def parse_timestamp_seconds(ts: Any) -> tuple[str, float]:
    """Parse timestamp into (preserved_or_iso_str, epoch_seconds_float)."""
    if isinstance(ts, (int, float, np.integer, np.floating)):
        sec = float(ts)
        iso = datetime.fromtimestamp(sec, tz=timezone.utc).isoformat()
        return iso, sec
    ts_str = str(ts).strip()
    parsed = pd.Timestamp(ts_str)
    if pd.isna(parsed):
        raise ValueError(f"Unparseable timestamp: {ts!r}")
    return ts_str, float(parsed.value / 1e9)


def validate_incident_card(card: dict[str, Any]) -> None:
    """Validate an Incident Card dict against the incident schema."""
    required_top = {
        "incident_id",
        "mode",
        "what",
        "when",
        "where",
        "why_it_may_have_happened",
        "why_detected_evidence",
        "next_steps",
    }
    missing = required_top - set(card.keys())
    if missing:
        raise ValueError(f"Incident card missing top-level keys: {sorted(missing)}")

    uuid.UUID(str(card["incident_id"]))
    if card["mode"] not in {"replay", "live"}:
        raise ValueError(f"Invalid mode: {card['mode']!r}")

    if "mitre_attack" in card and card["mitre_attack"] not in VALID_MITRE_TAGS:
        raise ValueError(f"Invalid mitre_attack tag: {card['mitre_attack']!r}")

    if "suppressed" in card and not isinstance(card["suppressed"], bool):
        raise ValueError(f"suppressed must be bool, got {card['suppressed']!r}")

    what = card["what"]
    for k in ("attack_type", "severity", "detection_layer", "confidence", "summary"):
        if k not in what:
            raise ValueError(f"what missing key: {k}")

    atk = what["attack_type"]
    if atk not in KNOWLEDGE_BASE:
        raise ValueError(f"Invalid attack_type: {atk!r}")
    if what["severity"] != KNOWLEDGE_BASE[atk]["severity"]:
        raise ValueError(f"Severity mismatch for {atk}: {what['severity']!r}")

    layer = what["detection_layer"]
    if layer not in {1, 2, 3}:
        raise ValueError(f"Invalid detection_layer: {layer!r}")

    conf = what["confidence"]
    if layer == 2:
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
            raise ValueError(f"Layer 2 confidence must be float in [0, 1], got {conf!r}")
    else:
        if conf is not None:
            raise ValueError(f"Layer {layer} confidence must be None, got {conf!r}")

    if not isinstance(what["summary"], str) or not what["summary"].strip():
        raise ValueError("what.summary must be a non-empty string")

    when = card["when"]
    for k in ("first_seen", "last_seen", "duration_sec", "flow_count"):
        if k not in when:
            raise ValueError(f"when missing key: {k}")
    if not isinstance(when["first_seen"], str) or not when["first_seen"]:
        raise ValueError("when.first_seen must be non-empty string")
    if not isinstance(when["last_seen"], str) or not when["last_seen"]:
        raise ValueError("when.last_seen must be non-empty string")
    if float(when["duration_sec"]) < 0.0:
        raise ValueError(f"when.duration_sec must be >= 0, got {when['duration_sec']}")
    if int(when["flow_count"]) < 1:
        raise ValueError(f"when.flow_count must be >= 1, got {when['flow_count']}")

    where = card["where"]
    for k in ("src_ip", "src_port", "dst_ip", "dst_port", "protocol"):
        if k not in where:
            raise ValueError(f"where missing key: {k}")

    ev = card["why_detected_evidence"]
    if not isinstance(ev, dict) or not ev:
        raise ValueError("why_detected_evidence must be a non-empty dict")
    if layer == 1:
        for k in ("rule_id", "observed_value", "threshold"):
            if k not in ev:
                raise ValueError(f"Layer 1 evidence missing {k}")
    elif layer == 2:
        if "top_shap_features" not in ev or not ev["top_shap_features"]:
            raise ValueError("Layer 2 evidence missing top_shap_features")
    elif layer == 3:
        for k in ("score", "threshold", "anomaly_percentile", "top_deviating_features"):
            if k not in ev:
                raise ValueError(f"Layer 3 evidence missing {k}")
        pct = float(ev["anomaly_percentile"])
        if not (0.0 <= pct <= 100.0):
            raise ValueError(f"anomaly_percentile must be in [0, 100], got {pct}")

    if not isinstance(card["why_it_may_have_happened"], str) or not card["why_it_may_have_happened"]:
        raise ValueError("why_it_may_have_happened must be non-empty string")
    if not isinstance(card["next_steps"], list) or not card["next_steps"]:
        raise ValueError("next_steps must be a non-empty list")


def _max_backtick_run(text: str) -> int:
    max_run = 0
    cur = 0
    for ch in text:
        if ch == "`":
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return max_run


def md_code_span(value: Any) -> str:
    """Format an arbitrary value as a safe inline Markdown code span."""
    s = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    max_run = _max_backtick_run(s)
    if max_run == 0:
        return f"`{s}`"
    fence = "`" * (max_run + 1)
    return f"{fence} {s} {fence}"


def md_safe_inline(value: Any) -> str:
    """Neutralize newlines and Markdown link/control characters in inline prose."""
    s = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    out: list[str] = []
    for ch in s:
        if ch in "\\`[]()<>*~|":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def md_fenced_json(payload: Any) -> str:
    """Wrap JSON payload in a dynamic backtick fence that payload backticks cannot close."""
    body = json.dumps(payload, indent=2)
    fence = "`" * max(3, _max_backtick_run(body) + 1)
    return f"{fence}json\n{body}\n{fence}"


def incident_card_to_markdown(card: dict[str, Any]) -> str:
    """Format an Incident Card dict as a clean Markdown report."""
    what = card.get("what", {})
    when = card.get("when", {})
    where = card.get("where", {})
    ev = card.get("why_detected_evidence", {})
    mitre = card.get("mitre_attack")
    suppressed = bool(card.get("suppressed", False))

    src_port = where.get("src_port")
    dst_port = where.get("dst_port")
    src_ep = f"{where.get('src_ip', '')}:{src_port}" if src_port is not None else str(where.get("src_ip", ""))
    dst_ep = f"{where.get('dst_ip', '')}:{dst_port}" if dst_port is not None else str(where.get("dst_ip", ""))

    lines = [
        f"# Incident Report: {md_safe_inline(what.get('attack_type', 'UNKNOWN'))} ({md_safe_inline(what.get('severity', 'MEDIUM'))})",
        "",
        f"- **Incident ID:** {md_code_span(card.get('incident_id', ''))}",
        f"- **Mode:** {md_code_span(card.get('mode', ''))}",
        f"- **Detection Layer:** {md_code_span('Layer ' + str(what.get('detection_layer', '')))}",
        f"- **Confidence:** {md_code_span(what.get('confidence'))}",
        f"- **MITRE ATT&CK:** {md_code_span(mitre if mitre else 'None')}",
        f"- **Suppressed (Allowlist):** {md_code_span(suppressed)}",
    ]
    if card.get("source"):
        lines.append(f"- **Source:** {md_code_span(card['source'])}")
    if suppressed and card.get("suppression_reason"):
        lines.append(f"- **Suppression Reason:** {md_safe_inline(card['suppression_reason'])}")
    lines.extend(
        [
            "",
            "## Summary",
            md_safe_inline(what.get("summary", "")),
            "",
            "## When",
            f"- **First Seen:** {md_code_span(when.get('first_seen', ''))}",
            f"- **Last Seen:** {md_code_span(when.get('last_seen', ''))}",
            f"- **Duration (sec):** {md_code_span(when.get('duration_sec', 0))}",
            f"- **Flow / Event Count:** {md_code_span(when.get('flow_count', 1))}",
            "",
            "## Where",
            f"- **Source:** {md_code_span(src_ep)}",
            f"- **Destination:** {md_code_span(dst_ep)}",
            f"- **Protocol:** {md_code_span(where.get('protocol', ''))}",
        ]
    )
    if where.get("server_name"):
        lines.append(f"- **Server / Domain Name:** {md_code_span(where['server_name'])}")
    lines.extend(
        [
            "",
            "## Why It May Have Happened",
            md_safe_inline(card.get("why_it_may_have_happened", "")),
            "",
            "## Detection Evidence",
            md_fenced_json(ev),
            "",
            "## Recommended Next Steps",
        ]
    )
    for step in card.get("next_steps", []):
        lines.append(f"- {md_safe_inline(step)}")
    lines.append("")
    return "\n".join(lines)


def append_false_alarm_feedback(
    card: dict[str, Any],
    feedback_path: str | Path,
    *,
    mode: str,
    note: str = "",
) -> dict[str, Any]:
    """Append a false-alarm feedback entry to JSONL locally (no automatic retraining)."""
    out_p = Path(feedback_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    what = card.get("what", {})
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "incident_id": str(card.get("incident_id", "")),
        "mode": str(mode),
        "label": "false_alarm",
        "auto_retrain": False,
        "attack_type": what.get("attack_type"),
        "detection_layer": what.get("detection_layer"),
        "mitre_attack": card.get("mitre_attack"),
        "where": card.get("where", {}),
        "note": str(note),
    }
    with out_p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record) + "\n")
    return record


@dataclass
class _IncidentGroup:
    incident_id: str
    mode: str
    attack_type: str
    severity: str
    detection_layer: int
    confidence: float | None
    summary: str
    mitre_attack: str | None
    suppressed: bool
    suppression_reason: str | None
    first_seen_str: str
    last_seen_str: str
    earliest_start_sec: float
    latest_end_sec: float
    last_seen_sec: float
    flow_count: int
    last_emitted_flow_count: int
    last_emitted_duration_sec: float
    where: dict[str, Any]
    why_it_may_have_happened: str
    why_detected_evidence: dict[str, Any]
    next_steps: list[str]
    source: str | None = None

    def duration_sec(self) -> float:
        return round(max(0.0, self.latest_end_sec - self.earliest_start_sec), 6)

    def to_card(self) -> dict[str, Any]:
        card: dict[str, Any] = {
            "incident_id": self.incident_id,
            "mode": self.mode,
            "mitre_attack": self.mitre_attack,
            "suppressed": self.suppressed,
            "what": {
                "attack_type": self.attack_type,
                "severity": self.severity,
                "detection_layer": self.detection_layer,
                "confidence": self.confidence,
                "summary": self.summary,
            },
            "when": {
                "first_seen": self.first_seen_str,
                "last_seen": self.last_seen_str,
                "duration_sec": self.duration_sec(),
                "flow_count": int(self.flow_count),
            },
            "where": dict(self.where),
            "why_it_may_have_happened": self.why_it_may_have_happened,
            "why_detected_evidence": dict(self.why_detected_evidence),
            "next_steps": list(self.next_steps),
        }
        if self.suppressed and self.suppression_reason:
            card["suppression_reason"] = self.suppression_reason
        if self.source:
            card["source"] = self.source
        return card


class IncidentEngine:
    """Runs Layer 1/2/3 arbitration, alert-only SHAP, 60s alert grouping, allowlist, MITRE tags, and JSONL output."""

    def __init__(
        self,
        *,
        mode: str,
        output_path: str | Path | None,
        l1_engine: Layer1RuleEngine,
        l2_model: Any,
        l2_threshold: float,
        l3_bundle: dict[str, Any],
        l3_threshold: float,
        l3_medians: dict[str, float],
        l3_iqrs: dict[str, float],
        grouping_window_sec: float = 60.0,
        schema_path: str | Path = "artifacts/feature_schema.json",
        shap_explainer: Any | None = None,
        allowlist_rules: list[dict[str, Any]] | None = None,
        dos_scope: str = "network",
    ) -> None:
        if mode not in {"replay", "live"}:
            raise ValueError(f"mode must be 'replay' or 'live', got {mode!r}")
        self.mode = mode
        self.output_path = Path(output_path) if output_path is not None else None
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.in_memory_records: list[dict[str, Any]] = []
        self.l1_engine = l1_engine
        self.l2_model = l2_model
        self.l2_threshold = float(l2_threshold)
        self.l3_bundle = l3_bundle
        self.l3_model = l3_bundle["model"]
        self.l3_sorted_ref_scores = np.asarray(l3_bundle["sorted_val_benign_scores"], dtype=np.float32)
        self.l3_threshold = float(l3_threshold)
        self.l3_medians = dict(l3_medians)
        self.l3_iqrs = dict(l3_iqrs)
        self.grouping_window_sec = float(grouping_window_sec)
        self.schema_path = Path(schema_path)
        self._shap_explainer = shap_explainer
        self.allowlist = AllowlistMatcher(allowlist_rules)
        self.dos_scope = dos_scope

        self._active_groups: dict[tuple[str, str, str, bool], _IncidentGroup] = {}
        self.stats: dict[str, Any] = {
            "flows_processed": 0,
            "alerts_total": 0,
            "logged_alerts_total": 0,
            "suppressed_alerts_total": 0,
            "unknown_anomalies": 0,
            "incidents_opened": 0,
            "suppressed_incidents_opened": 0,
            "incidents_updated": 0,
            "records_written": 0,
            "layer_alert_counts": {"1": 0, "2": 0, "3": 0},
            "class_alert_counts": {},
        }

    @classmethod
    def from_config(
        cls,
        *,
        mode: str,
        config_path: str | Path = "configs/config.yaml",
        project_root: str | Path | None = None,
        output_path: str | Path | None = None,
        in_memory_only: bool = False,
    ) -> "IncidentEngine":
        cfg_p = Path(config_path)
        root = Path(project_root).resolve() if project_root is not None else (
            cfg_p.resolve().parent.parent if cfg_p.resolve().parent.name == "configs" else cfg_p.resolve().parent
        )
        resolved_cfg = cfg_p if cfg_p.is_absolute() else (root / cfg_p)
        cfg = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))

        paths = cfg["paths"]
        schema_path = root / paths["feature_schema"]
        rules_path = root / paths.get("rules_config", "configs/rules.yaml")
        allowlist_path = root / paths.get("allowlist_config", "configs/allowlist.yaml")
        l2_path = root / cfg["layer2"]["active_model_path"]
        l2_threshold = float(cfg["layer2"]["threshold"])
        l3_path = root / paths.get("layer3_model", cfg["layer3"]["model_path"])
        grouping_sec = float(cfg.get("incident_engine", {}).get("grouping_window_sec", 60.0))

        l1_engine = Layer1RuleEngine(rules_path)
        allowlist_rules = load_allowlist_rules(allowlist_path)
        l2_model, _ = load_model_artifact(l2_path, schema_path=schema_path)
        l3_bundle, _ = load_layer3_artifact(l3_path, schema_path=schema_path)
        l3_thresh, l3_meds, l3_iqrs, _ = resolve_layer3_settings(l3_bundle, cfg, project_root=root)

        if in_memory_only:
            out_p = None
        elif output_path is None:
            default_out = paths["alerts_replay"] if mode == "replay" else paths["alerts_live"]
            out_p = root / default_out
        else:
            out_p = Path(output_path)
            if not out_p.is_absolute():
                out_p = root / out_p

        return cls(
            mode=mode,
            output_path=out_p,
            l1_engine=l1_engine,
            l2_model=l2_model,
            l2_threshold=l2_threshold,
            l3_bundle=l3_bundle,
            l3_threshold=l3_thresh,
            l3_medians=l3_meds,
            l3_iqrs=l3_iqrs,
            grouping_window_sec=grouping_sec,
            schema_path=schema_path,
            allowlist_rules=allowlist_rules,
        )

    def _get_shap_explainer(self) -> Any:
        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(self.l2_model)
        return self._shap_explainer

    def _explain_l2_alert(self, x_row_df: pd.DataFrame, class_idx: int) -> list[dict[str, Any]]:
        """Compute TreeExplainer SHAP values ONLY for an alerting flow and return top 3 features."""
        explainer = self._get_shap_explainer()
        sv = explainer.shap_values(x_row_df)
        if isinstance(sv, list):
            vals = np.asarray(sv[class_idx])[0]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                vals = arr[0, :, class_idx]
            elif arr.ndim == 2:
                vals = arr[0, :]
            else:
                raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

        row_vals = x_row_df.iloc[0].to_numpy(dtype=np.float64)
        items: list[dict[str, Any]] = []
        for idx, feat in enumerate(FEATURE_ORDER):
            imp = float(vals[idx])
            direction = "increases_risk" if imp > 0.0 else ("decreases_risk" if imp < 0.0 else "neutral")
            items.append(
                {
                    "feature": feat,
                    "value": round(float(row_vals[idx]), 6),
                    "impact": round(imp, 6),
                    "direction": direction,
                }
            )
        items.sort(key=lambda d: (-abs(d["impact"]), FEATURE_ORDER.index(d["feature"])))
        return items[:3]

    def _write_card(self, card: dict[str, Any]) -> None:
        validate_incident_card(card)
        if self.output_path is not None:
            with self.output_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(card))
                f.write("\n")
        else:
            self.in_memory_records.append(card)
        self.stats["records_written"] += 1

    def _record_alert(
        self,
        *,
        attack_type: str,
        detection_layer: int,
        confidence: float | None,
        evidence: dict[str, Any],
        src_ip: str,
        src_port: int | None,
        dst_ip: str,
        dst_port: int | None,
        protocol: str,
        ts_str: str,
        flow_start_sec: float,
        duration_us: float,
        server_name: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        suppressed, suppress_reason = self.allowlist.match(
            src_ip=src_ip,
            src_port=src_port,
            dst_ip=dst_ip,
            dst_port=dst_port,
            protocol=protocol,
            attack_type=attack_type,
            evidence=evidence,
            server_name=server_name,
        )
        self.stats["logged_alerts_total"] += 1
        if suppressed:
            self.stats["suppressed_alerts_total"] += 1
        else:
            self.stats["alerts_total"] += 1
            self.stats["layer_alert_counts"][str(detection_layer)] += 1
            self.stats["class_alert_counts"][attack_type] = self.stats["class_alert_counts"].get(attack_type, 0) + 1
            if attack_type == "UNKNOWN":
                self.stats["unknown_anomalies"] += 1

        flow_end_sec = flow_start_sec + max(0.0, float(duration_us)) / 1_000_000.0
        key = (src_ip, dst_ip, attack_type, suppressed)
        existing = self._active_groups.get(key)

        if existing is not None:
            if (flow_start_sec - existing.earliest_start_sec) <= self.grouping_window_sec:
                existing.flow_count += 1
                if flow_start_sec >= existing.last_seen_sec:
                    existing.last_seen_sec = flow_start_sec
                    existing.last_seen_str = ts_str
                if flow_end_sec > existing.latest_end_sec:
                    existing.latest_end_sec = flow_end_sec
                if server_name and not existing.where.get("server_name"):
                    existing.where["server_name"] = str(server_name)
                return existing.to_card()
            self._close_group(key)

        kb = get_knowledge_entry(attack_type)
        mitre_tag = get_mitre_attack(attack_type, dos_scope=self.dos_scope)
        summary = f"Layer {detection_layer} detected {attack_type} from {src_ip} to {dst_ip}"
        where_port_dst = int(dst_port) if dst_port is not None else (None if source == "web_log" else 0)
        where_port_src = int(src_port) if src_port is not None else (None if source == "web_log" else 0)
        where_dict: dict[str, Any] = {
            "src_ip": str(src_ip),
            "src_port": where_port_src,
            "dst_ip": str(dst_ip),
            "dst_port": where_port_dst,
            "protocol": str(protocol).upper(),
        }
        if server_name:
            where_dict["server_name"] = str(server_name)

        ev_copy = dict(evidence)
        if server_name and "server_name" not in ev_copy:
            ev_copy["server_name"] = str(server_name)

        grp = _IncidentGroup(
            incident_id=str(uuid.uuid4()),
            mode=self.mode,
            attack_type=attack_type,
            severity=kb["severity"],
            detection_layer=int(detection_layer),
            confidence=confidence,
            summary=summary,
            mitre_attack=mitre_tag,
            suppressed=suppressed,
            suppression_reason=suppress_reason,
            first_seen_str=ts_str,
            last_seen_str=ts_str,
            earliest_start_sec=flow_start_sec,
            latest_end_sec=flow_end_sec,
            last_seen_sec=flow_start_sec,
            flow_count=1,
            last_emitted_flow_count=1,
            last_emitted_duration_sec=round(max(0.0, flow_end_sec - flow_start_sec), 6),
            where=where_dict,
            why_it_may_have_happened=kb["typical_objective"],
            why_detected_evidence=ev_copy,
            next_steps=kb["next_steps"],
            source=source,
        )
        self._active_groups[key] = grp
        card = grp.to_card()
        self._write_card(card)
        if suppressed:
            self.stats["suppressed_incidents_opened"] += 1
        else:
            self.stats["incidents_opened"] += 1
        return card

    def _close_group(self, key: tuple[str, str, str, bool]) -> dict[str, Any] | None:
        grp = self._active_groups.pop(key, None)
        if grp is None:
            return None
        cur_dur = grp.duration_sec()
        if grp.flow_count != grp.last_emitted_flow_count or abs(cur_dur - grp.last_emitted_duration_sec) > 1e-9:
            card = grp.to_card()
            self._write_card(card)
            grp.last_emitted_flow_count = grp.flow_count
            grp.last_emitted_duration_sec = cur_dur
            self.stats["incidents_updated"] += 1
            return card
        return None

    def flush_expired(self, now_sec: float) -> list[dict[str, Any]]:
        """Close and flush all active incident groups whose 60s window from first_seen has elapsed."""
        expired_keys = [
            k for k, grp in self._active_groups.items()
            if (now_sec - grp.earliest_start_sec) > self.grouping_window_sec
        ]
        emitted: list[dict[str, Any]] = []
        for k in expired_keys:
            card = self._close_group(k)
            if card is not None:
                emitted.append(card)
        return emitted

    def close(self) -> list[dict[str, Any]]:
        """Flush all remaining open incident groups on shutdown / end of replay."""
        emitted: list[dict[str, Any]] = []
        for k in list(self._active_groups.keys()):
            card = self._close_group(k)
            if card is not None:
                emitted.append(card)
        return emitted

    def latest_in_memory_incidents(self) -> list[dict[str, Any]]:
        """Return latest card per incident_id from in-memory records (for isolated demo sessions)."""
        latest_by_id: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for card in self.in_memory_records:
            iid = str(card["incident_id"])
            if iid not in latest_by_id:
                order.append(iid)
            latest_by_id[iid] = card
        return [latest_by_id[iid] for iid in order]

    def _arbitrate_and_emit(
        self,
        *,
        l1_match: Layer1Match | None,
        l2_pred_idx: int,
        l2_prob: float,
        l2_alert: bool,
        x_row_df: pd.DataFrame,
        l3_score: float | None,
        src_ip: str,
        src_port: int | None,
        dst_ip: str,
        dst_port: int | None,
        protocol: str,
        ts_str: str,
        flow_start_sec: float,
        duration_us: float,
        server_name: str | None = None,
    ) -> dict[str, Any] | None:
        if l1_match is not None and not (l1_match.attack_class == "UNKNOWN" and l2_alert):
            return self._record_alert(
                attack_type=l1_match.attack_class,
                detection_layer=1,
                confidence=None,
                evidence=l1_match.to_evidence(),
                src_ip=src_ip,
                src_port=src_port,
                dst_ip=dst_ip,
                dst_port=dst_port,
                protocol=protocol,
                ts_str=ts_str,
                flow_start_sec=flow_start_sec,
                duration_us=duration_us,
                server_name=server_name,
            )

        if l2_alert:
            atk_class = CLASSES[int(l2_pred_idx)]
            shap_top = self._explain_l2_alert(x_row_df, int(l2_pred_idx))
            ev: dict[str, Any] = {"top_shap_features": shap_top}
            if l1_match is not None and l1_match.attack_class == "UNKNOWN":
                ev["layer1_rule"] = l1_match.to_evidence()
            return self._record_alert(
                attack_type=atk_class,
                detection_layer=2,
                confidence=float(l2_prob),
                evidence=ev,
                src_ip=src_ip,
                src_port=src_port,
                dst_ip=dst_ip,
                dst_port=dst_port,
                protocol=protocol,
                ts_str=ts_str,
                flow_start_sec=flow_start_sec,
                duration_us=duration_us,
                server_name=server_name,
            )

        if l3_score is None:
            l3_score = float(compute_anomaly_scores(self.l3_model, x_row_df, schema_path=self.schema_path)[0])
        if l3_score >= self.l3_threshold:
            pct = compute_anomaly_percentile(l3_score, self.l3_sorted_ref_scores)
            top_dev = top_deviating_features(x_row_df.iloc[0], self.l3_medians, self.l3_iqrs, top_k=3)
            ev3 = {
                "score": round(float(l3_score), 6),
                "threshold": round(float(self.l3_threshold), 6),
                "anomaly_percentile": pct,
                "top_deviating_features": top_dev,
            }
            return self._record_alert(
                attack_type="UNKNOWN",
                detection_layer=3,
                confidence=None,
                evidence=ev3,
                src_ip=src_ip,
                src_port=src_port,
                dst_ip=dst_ip,
                dst_port=dst_port,
                protocol=protocol,
                ts_str=ts_str,
                flow_start_sec=flow_start_sec,
                duration_us=duration_us,
                server_name=server_name,
            )

        return None

    def process_flow(
        self,
        *,
        features_row: np.ndarray | pd.DataFrame,
        src_ip: str,
        src_port: int | None,
        dst_ip: str,
        dst_port: int | None,
        protocol: str,
        timestamp: Any,
        duration_us: float | None = None,
        pre_l1_match: Layer1Match | None = None,
        server_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Process a single finished flow through L1, L2, L3, arbitration, allowlist, and 60s grouping."""
        if isinstance(features_row, pd.DataFrame):
            x_df = ensure_float32_features(features_row, schema_path=self.schema_path)
            if len(x_df) != 1:
                raise ValueError(f"Expected 1 row in features_row, got {len(x_df)}.")
        else:
            arr = np.asarray(features_row, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            x_df = ensure_float32_features(arr, schema_path=self.schema_path)

        ts_str, start_sec = parse_timestamp_seconds(timestamp)
        dur_us = float(duration_us) if duration_us is not None else float(x_df.iloc[0]["flow_duration_us"])

        self.stats["flows_processed"] += 1
        l1_match = (
            pre_l1_match
            if pre_l1_match is not None
            else self.l1_engine.evaluate_flow(
                src_ip=str(src_ip),
                dst_ip=str(dst_ip),
                dst_port=int(dst_port or 0),
                timestamp_sec=start_sec,
                mode=self.mode,
            )
        )

        proba = self.l2_model.predict_proba(x_df)
        pred_idx_arr, max_prob_arr, alert_arr = apply_decision_rule(proba, threshold=self.l2_threshold, classes=CLASSES)
        l2_pred_idx = int(pred_idx_arr[0])
        l2_prob = float(max_prob_arr[0])
        l2_alert = bool(alert_arr[0])

        return self._arbitrate_and_emit(
            l1_match=l1_match,
            l2_pred_idx=l2_pred_idx,
            l2_prob=l2_prob,
            l2_alert=l2_alert,
            x_row_df=x_df,
            l3_score=None,
            src_ip=str(src_ip),
            src_port=src_port,
            dst_ip=str(dst_ip),
            dst_port=dst_port,
            protocol=str(protocol),
            ts_str=ts_str,
            flow_start_sec=start_sec,
            duration_us=dur_us,
            server_name=server_name,
        )

    def process_packet_l1_alert(
        self,
        *,
        l1_match: Layer1Match,
        src_ip: str,
        src_port: int | None,
        dst_ip: str,
        dst_port: int | None,
        protocol: str,
        timestamp: Any,
        server_name: str | None = None,
    ) -> dict[str, Any]:
        """Record an immediate Layer 1 packet-level alert (e.g., R3_SYN_BURST, R4_BAD_FLAGS in live mode)."""
        ts_str, start_sec = parse_timestamp_seconds(timestamp)
        return self._record_alert(
            attack_type=l1_match.attack_class,
            detection_layer=1,
            confidence=None,
            evidence=l1_match.to_evidence(),
            src_ip=str(src_ip),
            src_port=src_port,
            dst_ip=str(dst_ip),
            dst_port=dst_port,
            protocol=str(protocol),
            ts_str=ts_str,
            flow_start_sec=start_sec,
            duration_us=0.0,
            server_name=server_name,
        )

    def process_replay_batch(
        self,
        X_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        *,
        src_ip_col: str = "Src IP",
        src_port_col: str = "Src Port",
        dst_ip_col: str = "Dst IP",
        dst_port_col: str = "Dst Port",
        protocol_col: str = "Protocol",
        timestamp_col: str = "Timestamp",
    ) -> dict[str, Any]:
        """Process chronologically sorted replay flows efficiently with identical per-flow semantics."""
        X_valid = ensure_float32_features(X_df, schema_path=self.schema_path)
        n = len(X_valid)
        if n == 0:
            self.close()
            return dict(self.stats)

        proba = self.l2_model.predict_proba(X_valid)
        pred_idx_arr, max_prob_arr, alert_arr = apply_decision_rule(
            proba, threshold=self.l2_threshold, classes=CLASSES
        )

        src_ips = meta_df[src_ip_col].astype(str).tolist()
        src_ports = [int(p) if pd.notna(p) else 0 for p in meta_df[src_port_col].tolist()]
        dst_ips = meta_df[dst_ip_col].astype(str).tolist()
        dst_ports = [int(p) if pd.notna(p) else 0 for p in meta_df[dst_port_col].tolist()]
        protos = meta_df[protocol_col].astype(str).tolist()
        ts_raw = meta_df[timestamp_col].tolist()
        ts_parsed = pd.to_datetime(meta_df[timestamp_col], format="mixed")
        ts_secs = (ts_parsed.astype("int64").to_numpy() / 1e9).tolist()
        durations = X_valid["flow_duration_us"].to_numpy(dtype=np.float64).tolist()

        l1_matches: list[Layer1Match | None] = [None] * n
        need_l3_indices: list[int] = []
        for i in range(n):
            m1 = self.l1_engine.evaluate_flow(
                src_ip=src_ips[i],
                dst_ip=dst_ips[i],
                dst_port=dst_ports[i],
                timestamp_sec=ts_secs[i],
                mode=self.mode,
            )
            l1_matches[i] = m1
            l2_alert = bool(alert_arr[i])
            if m1 is None and not l2_alert:
                need_l3_indices.append(i)

        l3_scores_map: dict[int, float] = {}
        if need_l3_indices:
            X_l3 = X_valid.iloc[need_l3_indices]
            scores = compute_anomaly_scores(self.l3_model, X_l3, schema_path=self.schema_path)
            for idx_pos, score_val in zip(need_l3_indices, scores.tolist()):
                l3_scores_map[idx_pos] = float(score_val)

        for i in range(n):
            self.stats["flows_processed"] += 1
            self._arbitrate_and_emit(
                l1_match=l1_matches[i],
                l2_pred_idx=int(pred_idx_arr[i]),
                l2_prob=float(max_prob_arr[i]),
                l2_alert=bool(alert_arr[i]),
                x_row_df=X_valid.iloc[[i]],
                l3_score=l3_scores_map.get(i),
                src_ip=src_ips[i],
                src_port=src_ports[i],
                dst_ip=dst_ips[i],
                dst_port=dst_ports[i],
                protocol=protos[i],
                ts_str=str(ts_raw[i]).strip(),
                flow_start_sec=ts_secs[i],
                duration_us=durations[i],
            )

        self.close()
        return dict(self.stats)
