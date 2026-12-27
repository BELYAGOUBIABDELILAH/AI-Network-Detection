# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Layer 1 deterministic signature and sliding-window rules."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

FIN_FLAG = 0x01
SYN_FLAG = 0x02
RST_FLAG = 0x04
PSH_FLAG = 0x08
ACK_FLAG = 0x10
URG_FLAG = 0x20


@dataclass(frozen=True)
class Layer1Match:
    rule_id: str
    attack_class: str
    observed_value: Any
    threshold: Any
    details: dict[str, Any] = field(default_factory=dict)

    def to_evidence(self) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "rule_id": self.rule_id,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
        }
        if self.details:
            ev["details"] = dict(self.details)
        return ev


def load_rules_config(rules_path: str | Path = "configs/rules.yaml") -> dict[str, Any]:
    path = Path(rules_path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "rules" not in data:
        raise ValueError(f"Invalid rules config at {path}: missing top-level 'rules' key.")
    return data


def detect_bad_tcp_flags(tcp_flags: int) -> str | None:
    """Return bad flag pattern name if TCP flags match SYN+FIN, NULL, or FIN+PSH+URG."""
    flags = int(tcp_flags) & 0x3F
    if flags == 0:
        return "NULL"
    if (flags & (SYN_FLAG | FIN_FLAG)) == (SYN_FLAG | FIN_FLAG):
        return "SYN_FIN"
    if (flags & (FIN_FLAG | PSH_FLAG | URG_FLAG)) == (FIN_FLAG | PSH_FLAG | URG_FLAG):
        return "FIN_PSH_URG"
    return None


class Layer1RuleEngine:
    """Stateful Layer 1 rule evaluator supporting replay and live modes."""

    def __init__(self, rules_config: dict[str, Any] | str | Path = "configs/rules.yaml") -> None:
        if isinstance(rules_config, (str, Path)):
            cfg = load_rules_config(rules_config)
        else:
            cfg = rules_config
        self.rules_cfg: dict[str, Any] = cfg["rules"]

        r1 = self.rules_cfg.get("R1_BLOCKLIST", {})
        self.r1_enabled: bool = bool(r1.get("enabled", True))
        self.r1_modes: set[str] = set(r1.get("modes", ["replay", "live"]))
        self.r1_class: str = str(r1.get("class", "UNKNOWN"))
        self.blocklist_ips: set[str] = {str(ip).strip() for ip in r1.get("blocklist_ips", [])}

        r2 = self.rules_cfg.get("R2_PORT_SPREAD", {})
        self.r2_enabled: bool = bool(r2.get("enabled", True))
        self.r2_modes: set[str] = set(r2.get("modes", ["replay", "live"]))
        self.r2_class: str = str(r2.get("class", "PORTSCAN"))
        self.r2_window_sec: float = float(r2.get("window_sec", 10.0))
        self.r2_threshold: int = int(r2.get("distinct_ports_threshold", 50))

        r3 = self.rules_cfg.get("R3_SYN_BURST", {})
        self.r3_enabled: bool = bool(r3.get("enabled", True))
        self.r3_modes: set[str] = set(r3.get("modes", ["live"]))
        self.r3_class: str = str(r3.get("class", "DOS_DDOS"))
        self.r3_window_sec: float = float(r3.get("window_sec", 5.0))
        self.r3_threshold: int = int(r3.get("syn_without_ack_threshold", 200))

        r4 = self.rules_cfg.get("R4_BAD_FLAGS", {})
        self.r4_enabled: bool = bool(r4.get("enabled", True))
        self.r4_modes: set[str] = set(r4.get("modes", ["live"]))
        self.r4_class: str = str(r4.get("class", "PORTSCAN"))
        self.r4_patterns: set[str] = set(r4.get("bad_flag_patterns", ["SYN_FIN", "NULL", "FIN_PSH_URG"]))

        self._port_windows: dict[tuple[str, str], tuple[deque[tuple[float, int]], Counter[int]]] = {}
        self._syn_windows: dict[tuple[str, str], deque[float]] = {}
        self._last_gc_ts: float | None = None

    def reset(self) -> None:
        self._port_windows.clear()
        self._syn_windows.clear()
        self._last_gc_ts = None

    def _maybe_gc(self, now_sec: float) -> None:
        if self._last_gc_ts is not None and (now_sec - self._last_gc_ts) < 60.0:
            return
        self._last_gc_ts = now_sec
        port_cutoff = now_sec - self.r2_window_sec
        for k in list(self._port_windows.keys()):
            q, cnt = self._port_windows[k]
            while q and q[0][0] < port_cutoff:
                _, old_p = q.popleft()
                cnt[old_p] -= 1
                if cnt[old_p] == 0:
                    del cnt[old_p]
            if not q:
                del self._port_windows[k]

        syn_cutoff = now_sec - self.r3_window_sec
        for k in list(self._syn_windows.keys()):
            sq = self._syn_windows[k]
            while sq and sq[0] < syn_cutoff:
                sq.popleft()
            if not sq:
                del self._syn_windows[k]

    def _check_r1(self, src_ip: str, mode: str) -> Layer1Match | None:
        if not self.r1_enabled or mode not in self.r1_modes:
            return None
        if src_ip in self.blocklist_ips:
            return Layer1Match(
                rule_id="R1_BLOCKLIST",
                attack_class=self.r1_class,
                observed_value=src_ip,
                threshold="in_blocklist",
                details={"src_ip": src_ip},
            )
        return None

    def _check_r2(self, src_ip: str, dst_ip: str, dst_port: int, ts_sec: float, mode: str) -> Layer1Match | None:
        if not self.r2_enabled or mode not in self.r2_modes:
            return None
        key = (src_ip, dst_ip)
        state = self._port_windows.get(key)
        if state is None:
            state = (deque(), Counter())
            self._port_windows[key] = state
        q, cnt = state
        port_i = int(dst_port)
        q.append((ts_sec, port_i))
        cnt[port_i] += 1

        cutoff = ts_sec - self.r2_window_sec
        while q and q[0][0] < cutoff:
            _, old_p = q.popleft()
            cnt[old_p] -= 1
            if cnt[old_p] == 0:
                del cnt[old_p]

        distinct_ports = len(cnt)
        if distinct_ports > self.r2_threshold:
            return Layer1Match(
                rule_id="R2_PORT_SPREAD",
                attack_class=self.r2_class,
                observed_value=distinct_ports,
                threshold=self.r2_threshold,
                details={
                    "window_sec": self.r2_window_sec,
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "dst_port": port_i,
                },
            )
        return None

    def _check_r3(self, src_ip: str, dst_ip: str, tcp_flags: int, ts_sec: float, mode: str) -> Layer1Match | None:
        if not self.r3_enabled or mode not in self.r3_modes:
            return None
        is_syn_no_ack = ((int(tcp_flags) & SYN_FLAG) != 0) and ((int(tcp_flags) & ACK_FLAG) == 0)
        if not is_syn_no_ack:
            return None
        key = (src_ip, dst_ip)
        sq = self._syn_windows.get(key)
        if sq is None:
            sq = deque()
            self._syn_windows[key] = sq
        sq.append(ts_sec)
        cutoff = ts_sec - self.r3_window_sec
        while sq and sq[0] < cutoff:
            sq.popleft()

        syn_count = len(sq)
        if syn_count > self.r3_threshold:
            return Layer1Match(
                rule_id="R3_SYN_BURST",
                attack_class=self.r3_class,
                observed_value=syn_count,
                threshold=self.r3_threshold,
                details={
                    "window_sec": self.r3_window_sec,
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                },
            )
        return None

    def _check_r4(self, protocol: str, tcp_flags: int | None, mode: str) -> Layer1Match | None:
        if not self.r4_enabled or mode not in self.r4_modes:
            return None
        if str(protocol).upper() != "TCP" or tcp_flags is None:
            return None
        pattern = detect_bad_tcp_flags(tcp_flags)
        if pattern is not None and pattern in self.r4_patterns:
            return Layer1Match(
                rule_id="R4_BAD_FLAGS",
                attack_class=self.r4_class,
                observed_value=pattern,
                threshold=sorted(self.r4_patterns),
                details={"tcp_flags_int": int(tcp_flags) & 0x3F},
            )
        return None

    @staticmethod
    def _select_primary_match(matches: list[Layer1Match]) -> Layer1Match | None:
        if not matches:
            return None
        specific = [m for m in matches if m.attack_class != "UNKNOWN"]
        if specific:
            primary = specific[0]
            if len(matches) > 1:
                extra_rules = [m.rule_id for m in matches if m is not primary]
                details = dict(primary.details)
                details["also_matched_rules"] = extra_rules
                return Layer1Match(
                    rule_id=primary.rule_id,
                    attack_class=primary.attack_class,
                    observed_value=primary.observed_value,
                    threshold=primary.threshold,
                    details=details,
                )
            return primary
        return matches[0]

    def evaluate_flow(
        self,
        *,
        src_ip: str,
        dst_ip: str,
        dst_port: int,
        timestamp_sec: float,
        mode: str = "replay",
    ) -> Layer1Match | None:
        """Evaluate flow-level Layer 1 rules (R1_BLOCKLIST, R2_PORT_SPREAD) in chronological order."""
        self._maybe_gc(timestamp_sec)
        matches: list[Layer1Match] = []
        m1 = self._check_r1(src_ip, mode)
        if m1 is not None:
            matches.append(m1)
        m2 = self._check_r2(src_ip, dst_ip, dst_port, timestamp_sec, mode)
        if m2 is not None:
            matches.append(m2)
        return self._select_primary_match(matches)

    def evaluate_packet(
        self,
        *,
        src_ip: str,
        dst_ip: str,
        dst_port: int,
        protocol: str,
        tcp_flags: int | None,
        timestamp_sec: float,
        mode: str = "live",
        check_port_spread: bool = True,
    ) -> Layer1Match | None:
        """Evaluate packet-level / live rules (R1, R2 optional, R3_SYN_BURST, R4_BAD_FLAGS)."""
        self._maybe_gc(timestamp_sec)
        matches: list[Layer1Match] = []
        m1 = self._check_r1(src_ip, mode)
        if m1 is not None:
            matches.append(m1)
        if check_port_spread:
            m2 = self._check_r2(src_ip, dst_ip, dst_port, timestamp_sec, mode)
            if m2 is not None:
                matches.append(m2)
        if str(protocol).upper() == "TCP" and tcp_flags is not None:
            m4 = self._check_r4(protocol, tcp_flags, mode)
            if m4 is not None:
                matches.append(m4)
            m3 = self._check_r3(src_ip, dst_ip, tcp_flags, timestamp_sec, mode)
            if m3 is not None:
                matches.append(m3)
        return self._select_primary_match(matches)

    def evaluate_offline_dataframe(
        self,
        df_sorted: pd.DataFrame,
        *,
        src_ip_col: str = "Src IP",
        dst_ip_col: str = "Dst IP",
        dst_port_col: str = "Dst Port",
        ts_ns_col: str = "_ts_ns",
        mode: str = "replay",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run both-mode rules (R1, R2) across a pre-sorted chronological DataFrame.

        Returns (alert_mask, predicted_classes, rule_ids) aligned with df_sorted.
        """
        n = len(df_sorted)
        alert_mask = np.zeros(n, dtype=bool)
        pred_classes = np.full(n, "BENIGN", dtype=object)
        rule_ids = np.full(n, None, dtype=object)

        if n == 0:
            return alert_mask, pred_classes, rule_ids

        self.reset()
        src_ips = df_sorted[src_ip_col].astype(str).to_numpy()
        dst_ips = df_sorted[dst_ip_col].astype(str).to_numpy()
        dst_ports = df_sorted[dst_port_col].to_numpy()
        ts_ns = df_sorted[ts_ns_col].to_numpy()

        r1_active = self.r1_enabled and (mode in self.r1_modes) and bool(self.blocklist_ips)
        r2_active = self.r2_enabled and (mode in self.r2_modes)
        win_ns = int(round(self.r2_window_sec * 1_000_000_000))

        windows: dict[tuple[str, str], tuple[deque[tuple[int, int]], Counter[int]]] = {}
        for i in range(n):
            sip = src_ips[i]
            dip = dst_ips[i]
            p = int(dst_ports[i])
            t = int(ts_ns[i])

            r1_hit = r1_active and (sip in self.blocklist_ips)
            r2_hit = False
            if r2_active:
                key = (sip, dip)
                st = windows.get(key)
                if st is None:
                    st = (deque(), Counter())
                    windows[key] = st
                q, cnt = st
                q.append((t, p))
                cnt[p] += 1
                cutoff = t - win_ns
                while q and q[0][0] < cutoff:
                    _, old_p = q.popleft()
                    cnt[old_p] -= 1
                    if cnt[old_p] == 0:
                        del cnt[old_p]
                if len(cnt) > self.r2_threshold:
                    r2_hit = True

            if r2_hit:
                alert_mask[i] = True
                pred_classes[i] = self.r2_class
                rule_ids[i] = "R2_PORT_SPREAD"
            elif r1_hit:
                alert_mask[i] = True
                pred_classes[i] = self.r1_class
                rule_ids[i] = "R1_BLOCKLIST"

        return alert_mask, pred_classes, rule_ids
