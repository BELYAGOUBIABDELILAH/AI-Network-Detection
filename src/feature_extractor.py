# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""CICFlowMeter-compatible IPv4 TCP/UDP flow extractor."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.data_pipeline import derive_features

FIN_FLAG = 0x01
SYN_FLAG = 0x02
RST_FLAG = 0x04
PSH_FLAG = 0x08
ACK_FLAG = 0x10
URG_FLAG = 0x20

PROTO_TCP = 6
PROTO_UDP = 17



def _is_valid_hostname(name: str) -> bool:
    if not name or len(name) > 253 or name.endswith("."):
        return False
    labels = name.split(".")
    for lbl in labels:
        if not lbl or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        if not all(ch.isascii() and (ch.isalnum() or ch in "-_") for ch in lbl):
            return False
    return True


def extract_dns_query_name(payload: bytes, *, is_tcp: bool = False) -> str | None:
    """Extract DNS query QNAME strictly in memory from port-53 payload.

    Limitation: Encrypted DNS (DoH/DoT/DoQ) cannot be inspected and returns None.
    """
    if not payload:
        return None
    data = bytes(payload)
    if is_tcp and len(data) >= 14:
        tcp_dns_len = int.from_bytes(data[0:2], "big")
        if tcp_dns_len == len(data) - 2:
            data = data[2:]
    if len(data) < 13:
        return None
    flags = int.from_bytes(data[2:4], "big")
    qdcount = int.from_bytes(data[4:6], "big")
    if (flags & 0x8000) != 0 or qdcount < 1:
        return None
    pos = 12
    labels: list[str] = []
    while pos < len(data):
        length = data[pos]
        pos += 1
        if length == 0:
            break
        if (length & 0xC0) != 0 or length > 63 or (pos + length) > len(data):
            return None
        label = data[pos : pos + length].decode("ascii", errors="ignore")
        if not label:
            return None
        labels.append(label)
        pos += length
    else:
        return None
    if not labels:
        return None
    domain = ".".join(labels).strip(".").lower()
    return domain if _is_valid_hostname(domain) else None


def extract_tls_sni(payload: bytes) -> str | None:
    """Extract TLS ClientHello Server Name Indication (SNI) strictly in memory.

    Limitation: Encrypted Client Hello (ECH) / hidden SNI cannot be inspected and returns None.
    """
    if not payload or len(payload) < 44:
        return None
    data = bytes(payload)
    if data[0] != 0x16 or data[1] != 0x03 or data[2] > 0x04:
        return None
    rec_len = int.from_bytes(data[3:5], "big")
    rec_end = min(len(data), 5 + rec_len)
    if rec_end < 44 or data[5] != 0x01:
        return None
    pos = 5 + 4 + 2 + 32
    if pos >= rec_end:
        return None
    sid_len = data[pos]
    pos += 1 + sid_len
    if pos + 2 > rec_end:
        return None
    cs_len = int.from_bytes(data[pos : pos + 2], "big")
    pos += 2 + cs_len
    if pos >= rec_end:
        return None
    comp_len = data[pos]
    pos += 1 + comp_len
    if pos + 2 > rec_end:
        return None
    ext_total_len = int.from_bytes(data[pos : pos + 2], "big")
    pos += 2
    ext_end = min(rec_end, pos + ext_total_len)
    while pos + 4 <= ext_end:
        ext_type = int.from_bytes(data[pos : pos + 2], "big")
        ext_len = int.from_bytes(data[pos + 2 : pos + 4], "big")
        pos += 4
        if pos + ext_len > ext_end:
            return None
        if ext_type == 0x0000 and ext_len >= 5:
            list_len = int.from_bytes(data[pos : pos + 2], "big")
            sni_pos = pos + 2
            sni_end = min(pos + ext_len, sni_pos + list_len)
            while sni_pos + 3 <= sni_end:
                name_type = data[sni_pos]
                name_len = int.from_bytes(data[sni_pos + 1 : sni_pos + 3], "big")
                sni_pos += 3
                if sni_pos + name_len > sni_end:
                    return None
                if name_type == 0x00 and name_len > 0:
                    sni = data[sni_pos : sni_pos + name_len].decode("ascii", errors="ignore").strip().lower()
                    return sni if _is_valid_hostname(sni) else None
                sni_pos += name_len
        pos += ext_len
    return None


@dataclass(frozen=True)
class PacketInfo:
    """Normalized IPv4 TCP/UDP packet metadata for flow extraction."""

    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    payload_bytes: int
    tcp_flags: int
    timestamp_us: int
    server_name: str | None = None


@dataclass
class FinishedFlow:
    """Completed or timed-out flow with 7 base fields, metadata, and 12 float32 features."""

    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    flow_id: str
    flow_start_us: int
    flow_last_seen_us: int
    duration_us: int
    fwd_pkts: int
    bwd_pkts: int
    fwd_bytes: int
    bwd_bytes: int
    syn_cnt: int
    rst_cnt: int
    fin_cnt: int
    ack_cnt: int
    psh_cnt: int
    urg_cnt: int
    reason: str
    server_name: str | None = None

    @property
    def first_seen_iso(self) -> str:
        return datetime.fromtimestamp(self.flow_start_us / 1_000_000.0, tz=timezone.utc).isoformat()

    @property
    def last_seen_iso(self) -> str:
        return datetime.fromtimestamp(self.flow_last_seen_us / 1_000_000.0, tz=timezone.utc).isoformat()

    def to_features(self) -> np.ndarray:
        """Compute the exact 12 float32 features via shared derive_features()."""
        return derive_features(
            self.duration_us,
            self.fwd_pkts,
            self.bwd_pkts,
            self.fwd_bytes,
            self.bwd_bytes,
            self.syn_cnt,
            self.rst_cnt,
        )


@dataclass
class _ActiveFlow:
    key: tuple[tuple[str, int], tuple[str, int], str]
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: str
    flow_id: str
    flow_start_us: int
    flow_last_seen_us: int
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    syn_cnt: int = 0
    rst_cnt: int = 0
    fin_cnt: int = 0
    ack_cnt: int = 0
    psh_cnt: int = 0
    urg_cnt: int = 0
    fwd_fin_cnt: int = 0
    bwd_fin_cnt: int = 0
    tcp_state: str | None = None
    server_name: str | None = None

    def add_packet(self, pkt: PacketInfo) -> None:
        is_fwd = (pkt.src_ip == self.src_ip) and (pkt.src_port == self.src_port)
        if is_fwd:
            self.fwd_pkts += 1
            self.fwd_bytes += pkt.payload_bytes
        else:
            self.bwd_pkts += 1
            self.bwd_bytes += pkt.payload_bytes

        if pkt.timestamp_us > self.flow_last_seen_us:
            self.flow_last_seen_us = pkt.timestamp_us
        if pkt.server_name and not self.server_name:
            self.server_name = pkt.server_name

        if self.protocol == "TCP":
            flags = pkt.tcp_flags
            if flags & FIN_FLAG:
                self.fin_cnt += 1
                if is_fwd:
                    self.fwd_fin_cnt += 1
                else:
                    self.bwd_fin_cnt += 1
            if flags & SYN_FLAG:
                self.syn_cnt += 1
            if flags & RST_FLAG:
                self.rst_cnt += 1
            if flags & PSH_FLAG:
                self.psh_cnt += 1
            if flags & ACK_FLAG:
                self.ack_cnt += 1
            if flags & URG_FLAG:
                self.urg_cnt += 1

            if flags & FIN_FLAG:
                if self.tcp_state is None:
                    self.tcp_state = "FIRST_FIN"
                elif self.tcp_state == "FIRST_FIN" and self.fwd_fin_cnt > 0 and self.bwd_fin_cnt > 0:
                    self.tcp_state = "SECOND_FIN"
            elif flags & RST_FLAG:
                self.tcp_state = "READY_FOR_TERMINATION"
            elif flags & ACK_FLAG:
                if self.tcp_state == "SECOND_FIN":
                    self.tcp_state = "READY_FOR_TERMINATION"

    def to_finished(self, reason: str) -> FinishedFlow:
        duration_us = max(0, self.flow_last_seen_us - self.flow_start_us)
        return FinishedFlow(
            src_ip=self.src_ip,
            src_port=self.src_port,
            dst_ip=self.dst_ip,
            dst_port=self.dst_port,
            protocol=self.protocol,
            flow_id=self.flow_id,
            flow_start_us=self.flow_start_us,
            flow_last_seen_us=self.flow_last_seen_us,
            duration_us=duration_us,
            fwd_pkts=self.fwd_pkts,
            bwd_pkts=self.bwd_pkts,
            fwd_bytes=self.fwd_bytes,
            bwd_bytes=self.bwd_bytes,
            syn_cnt=self.syn_cnt,
            rst_cnt=self.rst_cnt,
            fin_cnt=self.fin_cnt,
            ack_cnt=self.ack_cnt,
            psh_cnt=self.psh_cnt,
            urg_cnt=self.urg_cnt,
            reason=reason,
            server_name=self.server_name,
        )


def make_flow_key(
    src_ip: str, src_port: int, dst_ip: str, dst_port: int, protocol: str
) -> tuple[tuple[str, int], tuple[str, int], str]:
    """Lookup key: two endpoints sorted + protocol."""
    ep_a = (str(src_ip), int(src_port))
    ep_b = (str(dst_ip), int(dst_port))
    if ep_a <= ep_b:
        return (ep_a, ep_b, str(protocol).upper())
    return (ep_b, ep_a, str(protocol).upper())


def parse_scapy_packet(pkt: Any) -> PacketInfo | None:
    """Convert a Scapy packet into PacketInfo if IPv4 TCP/UDP, else return None."""
    from scapy.layers.inet import IP, TCP, UDP

    if not pkt.haslayer(IP):
        return None
    ip_layer = pkt[IP]
    if getattr(ip_layer, "version", 4) != 4:
        return None

    src_ip = str(ip_layer.src)
    dst_ip = str(ip_layer.dst)
    ip_len = int(ip_layer.len) if getattr(ip_layer, "len", None) is not None else len(bytes(ip_layer))
    ip_hdr_bytes = int(ip_layer.ihl) * 4 if getattr(ip_layer, "ihl", None) is not None else 20

    ts_us = int(round(float(pkt.time) * 1_000_000.0))

    if pkt.haslayer(TCP):
        tcp_layer = pkt[TCP]
        tcp_hdr_bytes = int(tcp_layer.dataofs) * 4 if getattr(tcp_layer, "dataofs", None) is not None else 20
        payload_bytes = max(0, ip_len - ip_hdr_bytes - tcp_hdr_bytes)
        sport = int(tcp_layer.sport)
        dport = int(tcp_layer.dport)
        srv_name: str | None = None
        if payload_bytes > 0 and tcp_layer.payload:
            raw_pl = bytes(tcp_layer.payload)[:payload_bytes]
            if sport == 53 or dport == 53:
                srv_name = extract_dns_query_name(raw_pl, is_tcp=True)
            else:
                srv_name = extract_tls_sni(raw_pl)
        return PacketInfo(
            src_ip=src_ip,
            src_port=sport,
            dst_ip=dst_ip,
            dst_port=dport,
            protocol="TCP",
            payload_bytes=payload_bytes,
            tcp_flags=int(tcp_layer.flags),
            timestamp_us=ts_us,
            server_name=srv_name,
        )

    if pkt.haslayer(UDP):
        udp_layer = pkt[UDP]
        udp_len = int(udp_layer.len) if getattr(udp_layer, "len", None) is not None else max(8, ip_len - ip_hdr_bytes)
        payload_bytes = max(0, min(udp_len, max(0, ip_len - ip_hdr_bytes)) - 8)
        sport = int(udp_layer.sport)
        dport = int(udp_layer.dport)
        srv_name = None
        if payload_bytes > 0 and (sport == 53 or dport == 53) and udp_layer.payload:
            raw_pl = bytes(udp_layer.payload)[:payload_bytes]
            srv_name = extract_dns_query_name(raw_pl, is_tcp=False)
        return PacketInfo(
            src_ip=src_ip,
            src_port=sport,
            dst_ip=dst_ip,
            dst_port=dport,
            protocol="UDP",
            payload_bytes=payload_bytes,
            tcp_flags=0,
            timestamp_us=ts_us,
            server_name=srv_name,
        )

    return None


class FlowExtractor:
    """CICFlowMeter-aligned bidirectional IPv4 TCP/UDP flow extractor with 120s timeout & LRU eviction."""

    def __init__(
        self,
        *,
        flow_timeout_sec: float = 120.0,
        max_flows: int = 100000,
    ) -> None:
        if flow_timeout_sec <= 0:
            raise ValueError("flow_timeout_sec must be > 0")
        if max_flows < 1:
            raise ValueError("max_flows must be >= 1")
        self.flow_timeout_us: int = int(round(float(flow_timeout_sec) * 1_000_000.0))
        self.max_flows: int = int(max_flows)
        self._flows: OrderedDict[tuple[tuple[str, int], tuple[str, int], str], _ActiveFlow] = OrderedDict()
        self.evicted_count: int = 0
        self.timed_out_count: int = 0
        self.terminated_count: int = 0

    @property
    def active_flow_count(self) -> int:
        return len(self._flows)

    def _start_new_flow(
        self,
        key: tuple[tuple[str, int], tuple[str, int], str],
        pkt: PacketInfo,
        *,
        src_ip: str | None = None,
        src_port: int | None = None,
        dst_ip: str | None = None,
        dst_port: int | None = None,
    ) -> tuple[_ActiveFlow, list[FinishedFlow]]:
        emitted: list[FinishedFlow] = []
        if len(self._flows) >= self.max_flows:
            _, lru_flow = self._flows.popitem(last=False)
            self.evicted_count += 1
            emitted.append(lru_flow.to_finished("evicted_lru"))

        s_ip = src_ip if src_ip is not None else pkt.src_ip
        s_port = src_port if src_port is not None else pkt.src_port
        d_ip = dst_ip if dst_ip is not None else pkt.dst_ip
        d_port = dst_port if dst_port is not None else pkt.dst_port
        proto_num = PROTO_TCP if pkt.protocol == "TCP" else PROTO_UDP
        flow_id = f"{s_ip}-{d_ip}-{s_port}-{d_port}-{proto_num}"

        flow = _ActiveFlow(
            key=key,
            src_ip=s_ip,
            src_port=s_port,
            dst_ip=d_ip,
            dst_port=d_port,
            protocol=pkt.protocol,
            flow_id=flow_id,
            flow_start_us=pkt.timestamp_us,
            flow_last_seen_us=pkt.timestamp_us,
        )
        flow.add_packet(pkt)
        self._flows[key] = flow
        self._flows.move_to_end(key, last=True)
        return flow, emitted

    def process_packet(self, pkt: PacketInfo) -> list[FinishedFlow]:
        """Ingest one PacketInfo and return any flows finalized by timeout, termination, or LRU eviction."""
        emitted: list[FinishedFlow] = []
        key = make_flow_key(pkt.src_ip, pkt.src_port, pkt.dst_ip, pkt.dst_port, pkt.protocol)
        flow = self._flows.get(key)

        if flow is not None:
            if (pkt.timestamp_us - flow.flow_start_us) > self.flow_timeout_us:
                self._flows.pop(key)
                self.timed_out_count += 1
                emitted.append(flow.to_finished("timeout_120s"))

                if pkt.protocol != "TCP":
                    flow, ev_list = self._start_new_flow(key, pkt)
                elif flow.tcp_state == "READY_FOR_TERMINATION" and (pkt.tcp_flags & SYN_FLAG) and not (pkt.tcp_flags & ACK_FLAG):
                    flow, ev_list = self._start_new_flow(key, pkt)
                else:
                    flow, ev_list = self._start_new_flow(
                        key,
                        pkt,
                        src_ip=flow.src_ip,
                        src_port=flow.src_port,
                        dst_ip=flow.dst_ip,
                        dst_port=flow.dst_port,
                    )
                emitted.extend(ev_list)
            else:
                flow.add_packet(pkt)
                self._flows.move_to_end(key, last=True)
        else:
            flow, ev_list = self._start_new_flow(key, pkt)
            emitted.extend(ev_list)

        if flow.protocol == "TCP" and flow.tcp_state == "READY_FOR_TERMINATION":
            self._flows.pop(key, None)
            self.terminated_count += 1
            reason = "terminated_rst" if (pkt.tcp_flags & RST_FLAG) else "terminated_fin"
            emitted.append(flow.to_finished(reason))

        return emitted

    def expire_timeouts(self, now_us: int) -> list[FinishedFlow]:
        """Flush all active flows whose duration since flow_start_us exceeds flow_timeout_us."""
        expired_keys = [
            k for k, f in self._flows.items()
            if (now_us - f.flow_start_us) > self.flow_timeout_us
        ]
        out: list[FinishedFlow] = []
        for k in expired_keys:
            f = self._flows.pop(k)
            self.timed_out_count += 1
            out.append(f.to_finished("timeout_120s"))
        return out

    def flush_all(self) -> list[FinishedFlow]:
        """Flush all remaining active flows (on shutdown or end of PCAP)."""
        out: list[FinishedFlow] = []
        while self._flows:
            _, f = self._flows.popitem(last=False)
            out.append(f.to_finished("eof_flush"))
        return out


def extract_from_pcap(
    pcap_path: str | Path,
    *,
    flow_timeout_sec: float = 120.0,
    max_flows: int = 100000,
) -> list[FinishedFlow]:
    """Read a PCAP offline with Scapy PcapReader and extract all flows cleanly."""
    import scapy.layers.l2
    import scapy.layers.inet
    from scapy.utils import PcapReader

    extractor = FlowExtractor(flow_timeout_sec=flow_timeout_sec, max_flows=max_flows)
    finished: list[FinishedFlow] = []
    with PcapReader(str(pcap_path)) as reader:
        for raw_pkt in reader:
            pinfo = parse_scapy_packet(raw_pkt)
            if pinfo is None:
                continue
            finished.extend(extractor.process_packet(pinfo))
    finished.extend(extractor.flush_all())
    return finished
