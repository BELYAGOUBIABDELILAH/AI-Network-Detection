# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Unit tests for FlowExtractor (direction, FIN/RST termination, 120s timeout, LRU table limit)."""

from __future__ import annotations

import numpy as np

from src.data_pipeline import derive_features
from src.feature_extractor import (
    ACK_FLAG,
    FIN_FLAG,
    PSH_FLAG,
    RST_FLAG,
    SYN_FLAG,
    FlowExtractor,
    PacketInfo,
    make_flow_key,
    parse_scapy_packet,
)


def test_sorted_key_and_first_packet_defines_forward_direction() -> None:
    k1 = make_flow_key("192.168.1.20", 54321, "10.0.0.1", 80, "TCP")
    k2 = make_flow_key("10.0.0.1", 80, "192.168.1.20", 54321, "TCP")
    assert k1 == k2

    ext = FlowExtractor(flow_timeout_sec=120.0, max_flows=100)
    assert ext.process_packet(PacketInfo("192.168.1.20", 54321, "10.0.0.1", 80, "TCP", 0, SYN_FLAG, 1_000_000)) == []
    assert ext.process_packet(PacketInfo("10.0.0.1", 80, "192.168.1.20", 54321, "TCP", 0, SYN_FLAG | ACK_FLAG, 1_010_000)) == []
    assert ext.process_packet(PacketInfo("192.168.1.20", 54321, "10.0.0.1", 80, "TCP", 100, PSH_FLAG | ACK_FLAG, 1_020_000)) == []
    assert ext.process_packet(PacketInfo("10.0.0.1", 80, "192.168.1.20", 54321, "TCP", 500, PSH_FLAG | ACK_FLAG, 1_030_000)) == []

    flows = ext.flush_all()
    assert len(flows) == 1
    f = flows[0]
    assert f.src_ip == "192.168.1.20" and f.src_port == 54321
    assert f.dst_ip == "10.0.0.1" and f.dst_port == 80
    assert f.fwd_pkts == 2 and f.bwd_pkts == 2
    assert f.fwd_bytes == 100 and f.bwd_bytes == 500
    assert f.duration_us == 30_000
    assert f.syn_cnt == 2 and f.rst_cnt == 0
    expected_vec = derive_features(30_000, 2, 2, 100, 500, 2, 0)
    assert np.array_equal(f.to_features(), expected_vec)


def test_tcp_fin_and_rst_termination() -> None:
    ext = FlowExtractor(flow_timeout_sec=120.0, max_flows=100)

    ext.process_packet(PacketInfo("10.0.0.1", 1000, "10.0.0.2", 80, "TCP", 0, SYN_FLAG, 0))
    ext.process_packet(PacketInfo("10.0.0.2", 80, "10.0.0.1", 1000, "TCP", 0, SYN_FLAG | ACK_FLAG, 1000))
    ext.process_packet(PacketInfo("10.0.0.1", 1000, "10.0.0.2", 80, "TCP", 0, FIN_FLAG | ACK_FLAG, 2000))
    assert ext.process_packet(PacketInfo("10.0.0.2", 80, "10.0.0.1", 1000, "TCP", 0, FIN_FLAG | ACK_FLAG, 3000)) == []
    fin_flows = ext.process_packet(PacketInfo("10.0.0.1", 1000, "10.0.0.2", 80, "TCP", 0, ACK_FLAG, 4000))
    assert len(fin_flows) == 1
    assert fin_flows[0].reason == "terminated_fin"
    assert fin_flows[0].duration_us == 4000
    assert ext.active_flow_count == 0

    ext.process_packet(PacketInfo("10.0.0.1", 1001, "10.0.0.2", 81, "TCP", 0, SYN_FLAG, 10_000))
    rst_flows = ext.process_packet(PacketInfo("10.0.0.2", 81, "10.0.0.1", 1001, "TCP", 0, RST_FLAG | ACK_FLAG, 10_500))
    assert len(rst_flows) == 1
    assert rst_flows[0].reason == "terminated_rst"
    assert rst_flows[0].rst_cnt == 1 and rst_flows[0].syn_cnt == 1
    assert ext.active_flow_count == 0


def test_120s_timeout_and_no_5s_window() -> None:
    ext = FlowExtractor(flow_timeout_sec=120.0, max_flows=100)
    assert ext.process_packet(PacketInfo("10.0.0.1", 5000, "10.0.0.2", 53, "UDP", 40, 0, 0)) == []
    assert ext.process_packet(PacketInfo("10.0.0.2", 53, "10.0.0.1", 5000, "UDP", 120, 0, 10_000_000)) == []
    assert ext.active_flow_count == 1

    out = ext.process_packet(PacketInfo("10.0.0.2", 53, "10.0.0.1", 5000, "UDP", 30, 0, 120_000_001))
    assert len(out) == 1
    assert out[0].reason == "timeout_120s"
    assert out[0].src_ip == "10.0.0.1" and out[0].dst_ip == "10.0.0.2"
    assert out[0].fwd_pkts == 1 and out[0].bwd_pkts == 1
    assert out[0].duration_us == 10_000_000

    rem = ext.expire_timeouts(now_us=250_000_000)
    assert len(rem) == 1 and rem[0].reason == "timeout_120s"
    assert rem[0].src_ip == "10.0.0.2" and rem[0].dst_ip == "10.0.0.1"
    assert rem[0].fwd_bytes == 30

    assert ext.process_packet(PacketInfo("10.0.0.1", 6000, "10.0.0.2", 80, "TCP", 0, SYN_FLAG, 300_000_000)) == []
    assert ext.process_packet(PacketInfo("10.0.0.2", 80, "10.0.0.1", 6000, "TCP", 0, SYN_FLAG | ACK_FLAG, 300_010_000)) == []
    tcp_out = ext.process_packet(PacketInfo("10.0.0.2", 80, "10.0.0.1", 6000, "TCP", 64, PSH_FLAG | ACK_FLAG, 420_000_001))
    assert len(tcp_out) == 1 and tcp_out[0].reason == "timeout_120s"
    tcp_rem = ext.flush_all()
    assert len(tcp_rem) == 1
    assert tcp_rem[0].src_ip == "10.0.0.1" and tcp_rem[0].dst_ip == "10.0.0.2"
    assert tcp_rem[0].bwd_pkts == 1 and tcp_rem[0].bwd_bytes == 64


def test_max_flows_lru_eviction_by_last_seen() -> None:
    ext = FlowExtractor(flow_timeout_sec=120.0, max_flows=2)
    ext.process_packet(PacketInfo("10.0.0.1", 1001, "10.0.0.2", 53, "UDP", 10, 0, 1_000_000))
    ext.process_packet(PacketInfo("10.0.0.1", 1002, "10.0.0.2", 53, "UDP", 20, 0, 2_000_000))
    ext.process_packet(PacketInfo("10.0.0.1", 1001, "10.0.0.2", 53, "UDP", 15, 0, 3_000_000))

    evicted = ext.process_packet(PacketInfo("10.0.0.1", 1003, "10.0.0.2", 53, "UDP", 30, 0, 4_000_000))
    assert len(evicted) == 1
    assert evicted[0].reason == "evicted_lru"
    assert evicted[0].src_port == 1002
    assert ext.evicted_count == 1
    assert ext.active_flow_count == 2


def test_scapy_transport_payload_length_excludes_headers_and_padding() -> None:
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.l2 import Ether
    from scapy.packet import Padding

    raw_tcp = bytes(Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=12345, dport=80, flags="PA") / b"HELLO")
    pkt_tcp = Ether(raw_tcp)
    pkt_tcp.time = 100.0
    info_tcp = parse_scapy_packet(pkt_tcp)
    assert info_tcp is not None
    assert info_tcp.protocol == "TCP" and info_tcp.payload_bytes == 5

    raw_udp = bytes(Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / UDP(sport=50000, dport=53) / b"PING") + (b"\x00" * 18)
    pkt_udp = Ether(raw_udp)
    assert pkt_udp.haslayer(Padding)
    pkt_udp.time = 101.0
    info_udp = parse_scapy_packet(pkt_udp)
    assert info_udp is not None
    assert info_udp.protocol == "UDP" and info_udp.payload_bytes == 4
