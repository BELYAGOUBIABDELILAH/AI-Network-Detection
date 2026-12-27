# Architecture & Implementation Guide

This document details the three-layer hybrid detection pipeline, feature contract, `CICFlowMeter` extraction rules, repository layout, execution modes, and deployment configuration.

## 1. 3-Layer Pipeline & Arbitration

Every completed flow passes through Layers 1, 2, and 3 with deterministic arbitration (producing at most one Incident Card per flow before 60 s grouping):

1. **Layer 1 (Deterministic Rules, `src/layer1_rules.py`, `configs/rules.yaml`):**
   - `R1_BLOCKLIST` (`replay`, `live`): source IP blocklist (empty by default).
   - `R2_PORT_SPREAD` (`replay`, `live`): >50 distinct destination ports from one source to one host within 10 s (`PORTSCAN`).
   - `R3_SYN_BURST` (`live` only): >200 SYN packets without ACK from one source to one host within 5 s (`DOS_DDOS`).
   - `R4_BAD_FLAGS` (`live` only): TCP `SYN+FIN`, `NULL`, or `FIN+PSH+URG` flag combinations (`PORTSCAN`).
   - **Precedence vs. Layer 2:** Layer 1 takes precedence over Layer 2, **except** when Layer 1 predicts `UNKNOWN` (`R1_BLOCKLIST`) and Layer 2 predicts a specific attack class. In that case, the Layer 2 class is kept and the Layer 1 rule is recorded inside `why_detected_evidence`.
2. **Layer 2 (Supervised Classifier, `src/layer2_supervised.py`):**
   - `XGBClassifier` (`xgb_depth_10_est_300`, `max_depth=10`, `n_estimators=300`, `tree_method="hist"`, `2.6883 MB`), frozen at confidence threshold **`0.99`** (very strict) across 6 classes (`BENIGN`, `DOS_DDOS`, `PORTSCAN`, `BRUTE_FORCE`, `WEB_ATTACK`, `BOTNET`).
   - Decision rule: `pred_class = argmax_c P(c)`; alert if `pred_class != BENIGN` and `P(pred_class) >= 0.99`, else `BENIGN`.
3. **Layer 3 (`IsolationForest` Anomaly Layer, `src/layer3_zeroday.py`):**
   - `IsolationForest(n_estimators=100, random_state=42)` (`1.4343 MB`) trained on training-split `BENIGN` flows only and calibrated to a 2% false-positive rate on validation `BENIGN` (`threshold_2017 = 0.103652`), with an optional local calibration workflow (`calibrate`, requiring `>= 1000` clean live flows).
   - Inspects flows and alerts as `UNKNOWN` **only** when neither Layer 1 nor Layer 2 alerted.
4. **60 s Alert Grouping & Incident Cards (`src/incident_engine.py`, `src/knowledge_base.py`):**
   - Alerts sharing `(src_ip, dst_ip, attack_type)` within 60 s of `first_seen` are grouped under one `incident_id` into append-only JSONL cards (`data/alerts_replay.jsonl`, `data/alerts_live.jsonl`; initial record written at the first flow, updated record appended when the 60 s window closes or on shutdown).
   - Enriched with top 3 SHAP `TreeExplainer` contributions (Layer 2 alerts) or top 3 deviating features by `|value - benign_median| / benign_iqr` with `0 -> 1` fallback (Layer 3 alerts).
   - Fixed MITRE ATT&CK tags: `PORTSCAN`: `T1046`, `BRUTE_FORCE`: `T1110`, `DOS_DDOS`: `T1498` / `T1499`, `WEB_ATTACK`: `T1190`, `BOTNET` / `UNKNOWN`: `None`.
   - Allowlist suppression (`configs/allowlist.yaml`): allowlisted matches are logged with `"suppressed": true` and excluded from active unsuppressed counts. Supports Markdown export (`incident_card_to_markdown`) and local false-alarm feedback (`data/feedback.jsonl`, no auto-retraining).

## 2. 12 `float32` Flow Features (`derive_features()`)

Training, validation, test, replay, and live capture all compute the exact same 12 `float32` features in `src/data_pipeline.py` (`derive_features()`) from only 7 base fields (`duration_us`, `fwd_pkts`, `bwd_pkts`, `fwd_bytes`, `bwd_bytes`, `syn_cnt`, `rst_cnt`), never reading CSV rate/mean/IAT columns and using no feature scaler. Model loading validates against `artifacts/feature_schema.json` (`version: 1`, `dtype: "float32"`) and raises `ValueError` on mismatch. Saved `.joblib` model files use Python `pickle` serialization (`joblib.load`) and must come from trusted sources.

| # | Feature | Definition |
|---|---|---|
| 1 | `flow_duration_us` | `duration_us` |
| 2 | `tot_fwd_pkts` | `fwd_pkts` |
| 3 | `tot_bwd_pkts` | `bwd_pkts` |
| 4 | `totlen_fwd_bytes` | `fwd_bytes` |
| 5 | `totlen_bwd_bytes` | `bwd_bytes` |
| 6 | `flow_bytes_per_s` | `(fwd_bytes + bwd_bytes) / (duration_us / 1e6)` (`0` if `duration_us == 0`) |
| 7 | `flow_pkts_per_s` | `(fwd_pkts + bwd_pkts) / (duration_us / 1e6)` (`0` if `duration_us == 0`) |
| 8 | `fwd_pkt_len_mean` | `fwd_bytes / fwd_pkts` (`0` if `fwd_pkts == 0`) |
| 9 | `bwd_pkt_len_mean` | `bwd_bytes / bwd_pkts` (`0` if `bwd_pkts == 0`) |
| 10 | `flow_iat_mean_us` | `duration_us / (fwd_pkts + bwd_pkts - 1)` (`0` if `fwd_pkts + bwd_pkts < 2`) |
| 11 | `syn_flag_cnt` | `syn_cnt` |
| 12 | `rst_flag_cnt` | `rst_cnt` |

## 3. `CICFlowMeter` CNS 2022 (`13a0615`) Flow Extraction Rules

`src/feature_extractor.py` matches the CNS 2022 `GintsEngelen/CICFlowMeter` (`13a0615` / `55f60ad` era) behavior that generated Improved CIC-IDS2017 (documented with source line references in [docs/flow_rules.md](flow_rules.md)):

- **Flow timeout (`120 s`):** `120,000,000 us` from `flowStartTime` (the `5 s` `activityTimeout` is only for subflow active/idle stats, not a flow window). On `> 120 s` timeout, UDP closes and starts a new flow taking `src`/`dst` from the new packet, whereas active non-terminated TCP preserves the previous flow's `src`/`dst` direction.
- **TCP termination:** `FIN` in both forward and backward directions followed by `ACK`, or any `RST` packet, immediately finalizes and scores the flow.
- **Packet length & direction:** Transport payload bytes only (IPv4 + TCP/UDP headers and Ethernet trailing padding excluded); lookup key is sorted endpoints + protocol (`6` TCP / `17` UDP), with the first packet's sender defining forward `src`.
- **Flow table cap:** Configurable `max_flows: 100000` with LRU (`last_seen`) eviction.
- **`RST Flag Count` audit:** Explained the exact `+1` difference on `2,403` CSV rows (`627` in `friday.csv`) vs `Fwd RST Flags + Bwd RST Flags` from `BasicFlow.firstPacket()` pre-commit `890aec0`.

## 4. In-Memory DNS/SNI & Read-Only Web Access Log Detection

- **DNS & TLS SNI (`src/feature_extractor.py`, `src/flow_monitor.py`):** Extracts DNS query names (UDP/TCP port 53) and TLS ClientHello SNI in memory and attaches them only to Incident Card metadata (never as model features). Encrypted DNS (DoH/DoT) or Encrypted Client Hello (ECH) hides server names.
- **Web Access Log Rules (`src/web_log_detector.py`):** Read-only Nginx/Apache access log analyzer (`analyze_web_access_log()`) implementing `WL1_SQLI`, `WL2_PATH_PROBE`, and `WL3_FAILED_LOGIN` with masked tokens/passwords (`detection_layer: 1`, `source: "web_log"`, `where.protocol: "HTTP"`, `when.flow_count: <matched_lines>`, unknown ports `null`; HTTP `POST` bodies are not visible):

```python
from src.web_log_detector import analyze_web_access_log

cards = analyze_web_access_log("fixtures/sample_access.log", mode="replay")
```

## 5. CLI Modes & Production Systemd Deployment

- **Replay (`src/flow_monitor.py replay`):** Deterministic chronological CSV replay writing grouped Incident Cards to `data/alerts_replay.jsonl` (or `--output <path>` / `--append`).
- **Live Capture (`src/flow_monitor.py live`):** Live IPv4 TCP/UDP packet capture via Scapy `AsyncSniffer` (`store=False`, zero packets or payloads written to disk; alerts written to `data/alerts_live.jsonl`). Requires `libpcap0.8` and disabling NIC hardware offloading (`sudo ethtool -K eth0 gro off lro off`).
- **Local Calibration (`src/flow_monitor.py calibrate`):** Calibrates a local Layer 3 threshold from clean live traffic (**requires at least `1000` clean flows**, otherwise refuses with exit code `1`; active when `calibration.threshold_mode: "local"` is set in `configs/config.yaml`).
- **Systemd Deployment (`deploy/`):** See [deploy/README.md](../deploy/README.md) for the non-root `ai-ids` user (`CAP_NET_RAW`) and systemd setup (`deploy/ai-ids-monitor.service`, `deploy/ai-ids-dashboard.service`, localhost-only `127.0.0.1:8501` accessed via SSH tunnel `ssh -L 8501:localhost:8501 user@your-host`).

## 6. Repository Layout

```text
.
|-- streamlit_app.py                  # Public replay-only Streamlit Community Cloud entrypoint
|-- requirements.txt                  # 14 pinned Python 3.13 packages (tested on 3.13.18)
|-- artifacts/
|   |-- feature_schema.json           # 12 float32 feature contract (version 1)
|   |-- data_summary.json             # Deterministic pipeline & split counts
|   |-- layer2_validation_results.json# 11-run RF + XGBoost validation sweep
|   |-- benchmark_results.json        # Single-pass 2017 test, unseen-attack, latency, SHAP
|   `-- models/
|       |-- layer2_production.joblib  # Frozen xgb_depth_10_est_300 (2.69 MB) + .meta.json
|       `-- layer3_zeroday.joblib     # IsolationForest anomaly model (1.43 MB) + .meta.json
|-- configs/
|   |-- config.yaml                   # Paths, splits, thresholds, extractor & calibration settings
|   |-- columns.yaml                  # CSV header -> 7 base fields & metadata mapping
|   |-- labels.yaml                   # Raw label -> 6-class taxonomy mapping
|   |-- rules.yaml                    # Layer 1 rules (R1-R4)
|   `-- allowlist.yaml                # Optional suppression rules (logged, not active)
|-- deploy/
|   |-- README.md                     # Linux setup (Python 3.13 + uv, libpcap0.8, ethtool, SSH tunnel)
|   |-- ai-ids-monitor.service        # Systemd unit for non-root CAP_NET_RAW live monitor
|   `-- ai-ids-dashboard.service      # Systemd unit for localhost-only (127.0.0.1:8501) dashboard
|-- docs/
|   |-- architecture.md               # Detailed pipeline, 12 features, extraction, layout, CLI
|   |-- benchmarks.md                 # Data counts, validation sweep, 2017 test, latency, verification
|   |-- flow_rules.md                 # CICFlowMeter 13a0615 source-verified extraction rules
|   `-- images/                       # Screenshots of streamlit_app.py
|-- fixtures/
|   |-- sample_replay.csv             # 500 held-out test-vector rows incl. R2_PORT_SPREAD window
|   `-- sample_access.log             # Synthetic Nginx/Apache access log fixture
|-- src/
|   |-- data_pipeline.py              # Cleaning, derive_features(), >=95% conflict rule, 70/15/15 split
|   |-- layer1_rules.py               # R1-R4 deterministic rule evaluators
|   |-- layer2_supervised.py          # RF & XGBoost training + validation sweep
|   |-- layer3_zeroday.py             # IsolationForest training, 2% FPR threshold, deviation scoring
|   |-- knowledge_base.py             # Severity, typical objective, next steps, MITRE ATT&CK tags
|   |-- incident_engine.py            # 60 s grouping, SHAP/Layer-3 evidence, allowlist, JSONL/MD export
|   |-- feature_extractor.py          # Live Scapy flow builder + in-memory DNS/SNI extraction
|   |-- flow_monitor.py               # Unified CLI: replay, live, calibrate
|   |-- web_log_detector.py           # Read-only Nginx/Apache access log detector
|   |-- evaluate.py                   # 2017 test, unseen-attack, latency, and global SHAP evaluation
|   `-- dashboard.py                  # Full local dashboard + render_public_demo()
`-- tests/                            # 43 pytest tests
```

Author: Belyagoubi Abdelilah,
https://github.com/BELYAGOUBIABDELILAH
