# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Read-only Nginx/Apache access log detector.

Limitation: Standard web access logs do not contain HTTP POST bodies; only request lines,
query parameters, status codes, and headers logged on the access-log line are visible.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote_plus
import uuid

from src.incident_engine import AllowlistMatcher, load_allowlist_rules, validate_incident_card
from src.knowledge_base import get_knowledge_entry, get_mitre_attack

_LOG_LINE_RE = re.compile(
    r'^(?P<src_ip>\S+)\s+\S+\s+\S+\s+\[(?P<timestamp>[^\]]+)\]\s+'
    r'"(?P<method>[A-Z]+)\s+(?P<target>\S+)\s+(?P<proto>HTTP/[0-9.]+)"\s+'
    r'(?P<status>\d{3})\s+(?P<bytes>\S+)'
    r'(?:\s+"(?P<referer>[^"]*)"\s+"(?P<user_agent>[^"]*)")?'
)

_SENSITIVE_KV_RE = re.compile(
    r'(?i)(\b(?:password|passwd|pwd|pass|token|access_token|refresh_token|id_token|'
    r'oauth_token|csrf_token|auth_token|api_key|apikey|api_secret|secret|secret_key|'
    r'client_secret|private_key|auth|session|sessionid|sid|jwt|credential|sig|signature)'
    r'(?:=|%3d))(?:(?!(?:&|%26|#))[^\s"\'])+'
)
_AUTH_SCHEME_RE = re.compile(r'(?i)\b(Bearer|Basic|Digest|Token|ApiKey)\s+([A-Za-z0-9._~+/=-]+)')
_URL_USERINFO_RE = re.compile(r'(://)([^\s/@"\'<>:]+):([^\s/@"\'<>]+)(@)')

_SQLI_PATTERNS = [
    re.compile(r'(?i)\bunion\s+(?:all\s+)?select\b'),
    re.compile(r'(?i)(?:\'|"|\b)or\s+1\s*=\s*1\b'),
    re.compile(r"(?i)'\s*or\s*'[^']*'\s*=\s*'"),
    re.compile(r'(?i)\b(?:sleep|benchmark)\s*\(\s*\d+'),
    re.compile(r'(?i)\bwaitfor\s+delay\b'),
    re.compile(r'(?i)\binformation_schema\b'),
    re.compile(r'(?i)\bxp_cmdshell\b'),
    re.compile(r'(?i)\bload_file\s*\('),
    re.compile(r'(?i)\binto\s+outfile\b'),
    re.compile(r'(?i);\s*(?:drop|select|insert|update|delete)\b'),
]

_PATH_PROBE_PATTERNS = [
    re.compile(r'(?i)(?:\.\./|\.\.\\|%2e%2e)'),
    re.compile(r'(?i)/(?:\.env|\.git(?:/|$)|\.htaccess|\.htpasswd|\.aws/credentials)'),
    re.compile(r'(?i)/(?:wp-admin|wp-login\.php|xmlrpc\.php|phpmyadmin|pma|actuator|cgi-bin|server-status|etc/passwd)(?:/|\?|$)'),
]

_LOGIN_PATH_RE = re.compile(r'(?i)/(?:login|signin|auth|wp-login\.php|api/login|admin/login|oauth/token|session)(?:/|\?|$)')


def mask_sensitive_log_line(line: str) -> str:
    """Mask passwords, tokens, API keys, and auth secrets in a log line."""
    masked = _URL_USERINFO_RE.sub(r"\1***REDACTED***\4", line.rstrip("\r\n"))
    masked = _SENSITIVE_KV_RE.sub(r"\1***REDACTED***", masked)
    masked = _AUTH_SCHEME_RE.sub(r"\1 ***REDACTED***", masked)
    return masked


def parse_access_log_timestamp(ts_str: str) -> tuple[str, float]:
    """Parse Nginx/Apache CLF timestamp e.g. '26/Dec/2026:10:00:01 +0000' -> (iso_str, epoch_sec)."""
    dt = datetime.strptime(ts_str.strip(), "%d/%b/%Y:%H:%M:%S %z")
    return dt.isoformat(), dt.timestamp()


@dataclass(frozen=True)
class ParsedAccessLogEntry:
    src_ip: str
    ts_iso: str
    ts_sec: float
    method: str
    target: str
    protocol: str
    status: int
    masked_line: str


def parse_access_log_line(raw_line: str) -> ParsedAccessLogEntry | None:
    """Parse one Nginx/Apache access log line in memory and immediately mask sensitive values."""
    line = raw_line.strip()
    if not line:
        return None
    m = _LOG_LINE_RE.match(line)
    if m is None:
        return None
    ts_iso, ts_sec = parse_access_log_timestamp(m.group("timestamp"))
    return ParsedAccessLogEntry(
        src_ip=m.group("src_ip"),
        ts_iso=ts_iso,
        ts_sec=ts_sec,
        method=m.group("method").upper(),
        target=m.group("target"),
        protocol="HTTP",
        status=int(m.group("status")),
        masked_line=mask_sensitive_log_line(line),
    )


def _match_sqli(target: str) -> str | None:
    decoded = unquote_plus(target)
    for pat in _SQLI_PATTERNS:
        if pat.search(target) or pat.search(decoded):
            return pat.pattern
    return None


def _match_path_probe(target: str) -> str | None:
    decoded = unquote_plus(target)
    for pat in _PATH_PROBE_PATTERNS:
        if pat.search(target) or pat.search(decoded):
            return pat.pattern
    return None


def analyze_web_access_log(
    log_path: str | Path,
    *,
    server_ip: str = "127.0.0.1",
    mode: str = "replay",
    output_jsonl: str | Path | None = None,
    allowlist_path: str | Path | None = None,
    allowlist_rules: list[dict[str, Any]] | None = None,
    failed_login_threshold: int = 5,
    failed_login_window_sec: float = 60.0,
    grouping_window_sec: float = 60.0,
) -> list[dict[str, Any]]:
    """Read-only analyzer for Nginx/Apache access logs producing validated Layer 1 Incident Cards.

    POST bodies are not visible in access logs. Only masked matching lines are stored.
    """
    if mode not in {"replay", "live"}:
        raise ValueError(f"mode must be 'replay' or 'live', got {mode!r}")

    path = Path(log_path)
    if not path.exists():
        raise FileNotFoundError(f"Web access log not found: {path}")

    if allowlist_rules is not None:
        matcher = AllowlistMatcher(allowlist_rules)
    elif allowlist_path is not None:
        matcher = AllowlistMatcher.from_yaml(allowlist_path)
    else:
        matcher = AllowlistMatcher([])

    entries: list[ParsedAccessLogEntry] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            parsed = parse_access_log_line(raw)
            if parsed is not None:
                entries.append(parsed)

    entries.sort(key=lambda e: e.ts_sec)

    failed_windows: dict[str, deque[ParsedAccessLogEntry]] = {}
    events: list[tuple[ParsedAccessLogEntry, str, str, Any]] = []

    for ent in entries:
        if _match_sqli(ent.target) is not None:
            events.append((ent, "WL1_SQLI", "WEB_ATTACK", "sqli_pattern"))
        elif _match_path_probe(ent.target) is not None:
            events.append((ent, "WL2_PATH_PROBE", "WEB_ATTACK", "path_probe_pattern"))

        is_failed_login = (ent.status in {401, 403}) and (
            _LOGIN_PATH_RE.search(ent.target) is not None or ent.status == 401
        )
        if is_failed_login:
            dq = failed_windows.setdefault(ent.src_ip, deque())
            dq.append(ent)
            cutoff = ent.ts_sec - float(failed_login_window_sec)
            while dq and dq[0].ts_sec < cutoff:
                dq.popleft()
            if len(dq) == int(failed_login_threshold):
                for prev in dq:
                    events.append((prev, "WL3_FAILED_LOGIN", "BRUTE_FORCE", int(failed_login_threshold)))
            elif len(dq) > int(failed_login_threshold):
                events.append((ent, "WL3_FAILED_LOGIN", "BRUTE_FORCE", int(failed_login_threshold)))

    groups: dict[tuple[str, str, str, str, bool], dict[str, Any]] = {}
    cards: list[dict[str, Any]] = []

    def _finalize(g: dict[str, Any]) -> dict[str, Any]:
        matched_lines: list[str] = g["matched_lines"]
        cnt = len(matched_lines)
        atk = g["attack_type"]
        kb = get_knowledge_entry(atk)
        mitre = get_mitre_attack(atk)
        rule_id = g["rule_id"]
        suppressed = g["suppressed"]
        sup_reason = g["suppression_reason"]
        ev: dict[str, Any] = {
            "rule_id": rule_id,
            "observed_value": cnt,
            "threshold": g["threshold"],
            "source": "web_log",
            "post_bodies_visible": False,
            "note": "POST bodies are not visible in web access logs.",
            "matched_lines": matched_lines,
        }
        card: dict[str, Any] = {
            "incident_id": str(uuid.uuid4()),
            "mode": mode,
            "source": "web_log",
            "mitre_attack": mitre,
            "suppressed": suppressed,
            "what": {
                "attack_type": atk,
                "severity": kb["severity"],
                "detection_layer": 1,
                "confidence": None,
                "summary": f"Layer 1 web log rule {rule_id} detected {atk} from {g['src_ip']} ({cnt} matched lines)",
            },
            "when": {
                "first_seen": g["first_seen_iso"],
                "last_seen": g["last_seen_iso"],
                "duration_sec": round(max(0.0, g["last_sec"] - g["first_sec"]), 6),
                "flow_count": cnt,
            },
            "where": {
                "src_ip": g["src_ip"],
                "src_port": None,
                "dst_ip": server_ip,
                "dst_port": None,
                "protocol": "HTTP",
            },
            "why_it_may_have_happened": kb["typical_objective"],
            "why_detected_evidence": ev,
            "next_steps": kb["next_steps"],
        }
        if suppressed and sup_reason:
            card["suppression_reason"] = sup_reason
        validate_incident_card(card)
        return card

    for ent, rule_id, atk, thresh in events:
        suppressed, sup_reason = matcher.match(
            src_ip=ent.src_ip,
            src_port=None,
            dst_ip=server_ip,
            dst_port=None,
            protocol="HTTP",
            attack_type=atk,
            evidence={"rule_id": rule_id},
        )
        gkey = (ent.src_ip, server_ip, atk, rule_id, suppressed)
        cur = groups.get(gkey)
        if cur is not None and (ent.ts_sec - cur["first_sec"]) <= float(grouping_window_sec):
            cur["last_sec"] = max(cur["last_sec"], ent.ts_sec)
            cur["last_seen_iso"] = ent.ts_iso
            cur["matched_lines"].append(ent.masked_line)
        else:
            if cur is not None:
                cards.append(_finalize(cur))
            groups[gkey] = {
                "src_ip": ent.src_ip,
                "attack_type": atk,
                "rule_id": rule_id,
                "threshold": thresh,
                "suppressed": suppressed,
                "suppression_reason": sup_reason,
                "first_sec": ent.ts_sec,
                "last_sec": ent.ts_sec,
                "first_seen_iso": ent.ts_iso,
                "last_seen_iso": ent.ts_iso,
                "matched_lines": [ent.masked_line],
            }

    for g in groups.values():
        cards.append(_finalize(g))

    if output_jsonl is not None:
        out_p = Path(output_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("a", encoding="utf-8", newline="\n") as f:
            for c in cards:
                f.write(json.dumps(c) + "\n")

    return cards
