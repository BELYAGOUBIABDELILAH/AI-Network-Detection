# Flow Extraction Rules (Derived from `GintsEngelen/CICFlowMeter` Source)

All rules below were checked directly against `https://github.com/GintsEngelen/CICFlowMeter` source code.

## 1. Resolution of the 627-Row `friday.csv` (`2,403` Total) `RST` Discrepancy

In `CICIDS2017_improved`, `"RST Flag Count" != "Fwd RST Flags" + "Bwd RST Flags"` on **2,403 rows** across the 5 CSVs (`friday.csv`: 627, `monday.csv`: 12, `thursday.csv`: 1,752, `tuesday.csv`: 5, `wednesday.csv`: 7). On **every single one of those 2,403 rows**, `RST Flag Count - (Fwd RST Flags + Bwd RST Flags) == 1`.

**Cause in `BasicFlow.java` (from `git show 890aec0`):**
- `checkFlags(BasicPacketInfo packet)` (lines 414-455; called from `firstPacket()` line 191 and `addPacket()` line 282) increments `flagCounts.get("RST").increment()` (line 428) whenever `packet.hasFlagRST()` is true. This counter is written as **`RST Flag Count`** in `dumpFlowBasedFeaturesEx()` (line 1355).
- Before commit `890aec0592bbcd8f8a8ac2c36018b41d87912867` (*"tcp retransmission features + fix minor bug on bwd/fwd rst counts"*, 2023-09-21), which is the codebase era that generated `CICIDS2017_improved` (Liu et al., CNS 2022), `BasicFlow.firstPacket(BasicPacketInfo packet)` incremented `fPSH_cnt`/`bPSH_cnt` and `fURG_cnt`/`bURG_cnt`, **but omitted `fRST_cnt++`/`bRST_cnt++` (and `fFIN_cnt++`/`bFIN_cnt++`)**, which existed only in `BasicFlow.addPacket(BasicPacketInfo packet)` (lines 308-310 and 338-340).
- Whenever the **first packet** of a flow carried `RST`, `RST Flag Count` (`flagCounts.get("RST")`) incremented by 1 via `checkFlags(packet)`, while `Fwd RST Flags` (`fRST_cnt`) and `Bwd RST Flags` (`bRST_cnt`) stayed 0 for that packet, creating a `+1` difference.
- Commit `890aec0` fixed this in `BasicFlow.firstPacket()` (`BasicFlow.java` lines 217-222 and 240-245).
- Keeping `rst_cnt: "RST Flag Count"` in `configs/columns.yaml` stays consistent with both the 2017 CSVs and current `CICFlowMeter`.

## 2. Lookup Key & Flow Direction

- **Lookup key**: Two endpoints `(src_ip, src_port)` and `(dst_ip, dst_port)` sorted symmetrically, plus `protocol` (`6` = TCP, `17` = UDP).
  - In `CICFlowMeter`: `BasicPacketInfo.fwdFlowId()` (line 77) and `BasicPacketInfo.bwdFlowId()` (line 82) build both directional strings; `FlowGenerator.addPacket()` (lines 80-86) matches an existing flow if either `fwdFlowId()` or `bwdFlowId()` is in `currentFlows`.
- **Forward vs. Backward**:
  - `BasicFlow` stores `this.src` / `this.srcPort` from the first packet (`BasicFlow.firstPacket()`, lines 180-187; `FlowGenerator.addPacket()`, lines 220-226).
  - Any packet whose `(packet.src, packet.srcPort)` matches `(flow.src, flow.srcPort)` is **forward** (`BasicFlow.java` lines 200, 287); packets from the opposite endpoint are **backward** (lines 223, 311).
  - `src/feature_extractor.py` follows the same rule: lookup key is the two sorted endpoints plus protocol, and `src` is the sender of the first packet.

## 3. Flow Timeout (`120 s`) and `5 s` Activity Timeout (CNS 2022 Dataset Era)

- `Cmd.java` (lines 27-28) and `CICFlowMeter.java` (line 67) pass:
  - `flowTimeout = 120000000L` (120 seconds in microseconds)
  - `activityTimeout = 5000000L` (5 seconds in microseconds)
- **`CICIDS2017_improved` dataset-generation commit (`13a061520b862d605eea746c79ca4033b30d98fc`, merging `55f60addd21ada7635a79ee3c596a389756552a6`, 2022-07 to 2022-10):**
  - In `FlowGenerator.addPacket(BasicPacketInfo packet)` (`src/main/java/cic/cs/unb/ca/jnetpcap/FlowGenerator.java`, lines 93-133):
    - Line 93-94: `(currentTimestamp - flow.getFlowStartTime()) > flowTimeOut` (`> 120,000,000 us` since **flow start** `flowStartTime`) closes and removes the active flow and starts a new flow.
    - Lines 113-117: `if (((flow.getTcpFlowState() == TcpFlowState.READY_FOR_TERMINATION) && packet.hasFlagSYN() && !packet.hasFlagACK()) || packet.getProtocol() != ProtocolEnum.TCP)`: for UDP (any non-TCP protocol), a `> 120 s` timeout from `flowStartTime` starts a brand-new flow whose `src`/`dst`/`srcPort`/`dstPort` come from the new `packet`, regardless of `flow.getLastSeen()`.
    - Lines 118-123 (`else`): for an active non-terminated **TCP** flow that timed out at `> 120 s`, the new continuation `BasicFlow` keeps `flow.getSrc()`, `flow.getDst()`, `flow.getSrcPort()`, `flow.getDstPort()` from the previous flow.
  - Later commits `0fed6df58be20b19c974d73f67a03a3eac4ccb42` (2023-09-22) and `60a75733efb80bfb2aa781c9d0548b1961af37d1` (2023-10-05) came **after** `13a0615`/`55f60ad` and changed UDP timeout handling to `createNewUdpFlow = (flow.getProtocol() == ProtocolEnum.UDP && currentTimestamp - flow.getLastSeen() > this.flowTimeOut)`. `src/feature_extractor.py` matches the **CNS 2022 `13a0615`/`55f60ad` dataset-generation commit**.
  - `activityTimeout` (`5,000,000 us`) is **only** passed to `BasicFlow.updateActiveIdleTime()` (`BasicFlow.java`) to compute `Active Mean/Std/Max/Min` and `Idle Mean/Std/Max/Min` subflow statistics; there is no 5-second flow window.
- `BasicFlow.getFlowDuration()` and `dumpFlowBasedFeaturesEx()` compute `flowDuration = flowLastSeen - flowStartTime` in microseconds.

## 4. TCP Termination (`FIN` and `RST`)

Per `FlowGenerator.java` (lines 161-190) and `TcpFlowState.java`:
- **`FIN` handling** (`FlowGenerator.java` lines 161-176; checked before `ACK` because `FIN+ACK` packets carry both bits):
  1. First `FIN` packet sets `tcpFlowState = FIRST_FIN_FLAG_RECEIVED`.
  2. Subsequent `FIN` packet when `fFIN_cnt > 0 && bFIN_cnt > 0` (`FIN` seen in both forward and backward directions) sets `tcpFlowState = SECOND_FIN_FLAG_RECEIVED`.
  3. Final `ACK` packet (lines 182-190) when `tcpFlowState == SECOND_FIN_FLAG_RECEIVED` sets `tcpFlowState = READY_FOR_TERMINATION`.
- **`RST` handling** (`FlowGenerator.java` lines 177-181):
  - Any `RST` packet immediately sets `tcpFlowState = READY_FOR_TERMINATION`.
- In `src/feature_extractor.py`, when a flow reaches `READY_FOR_TERMINATION` or exceeds `120 s` (`> 120,000,000 us` from `flow_start_us`), or is evicted via LRU `last_seen` when `len(flows) >= max_flows`, the flow is finalized and scored.

## 5. Packet Length Definition

Per `PacketReader.java` (`getIpv4Info`, lines 156-157, 167-168, 469-475):
- TCP: `packetInfo.setPayloadBytes(tcp.getPayloadLength())`
- UDP: `packetInfo.setPayloadBytes(udp.getPayloadLength())`
- `BasicFlow` accumulates `forwardBytes += packet.getPayloadBytes()` and `backwardBytes += packet.getPayloadBytes()` (`BasicFlow.java` lines 206, 229, 294, 324).
- **Transport payload bytes only** (IPv4 header and TCP/UDP headers are excluded, and Ethernet trailing padding is excluded by using IPv4 `Total Length - IHL*4 - TCP data_offset*4` for TCP or `UDP length - 8` for UDP).

## 6. Flag Counting

Per `BasicPacketInfo.java` (lines 148-155, 461-468) and `BasicFlow.checkFlags()` (lines 414-455):
- `FIN`, `SYN`, `RST`, `PSH`, `ACK`, `URG`, `CWR`, `ECE` are counted independently per packet (`+1` per packet where the flag bit is set, across both forward and backward packets, including the first packet).

## 7. In-Memory DNS and TLS Server Name Extraction

- `extract_dns_query_name()` (port 53, UDP/TCP) and `extract_tls_sni()` (TLS ClientHello `server_name` extension `0x0000`) run in memory inside `src/feature_extractor.py` (`parse_scapy_packet()`).
- Only the extracted lowercase hostname (`server_name`) is attached to `PacketInfo` / `FinishedFlow` and Incident Card metadata (`where.server_name` / `why_detected_evidence.server_name`). Raw packet payloads are never written to disk and `server_name` is **never** used as a model feature (models receive only the 12 `float32` flow features).
- **Limitation:** Encrypted DNS (DoH, DoT, DoQ) and Encrypted Client Hello (ECH) / hidden SNI cannot be inspected from plaintext wire fields and return `None`.

Author: Belyagoubi Abdelilah,
https://github.com/BELYAGOUBIABDELILAH
