# Explainable Hybrid AI Network IDS

A hybrid, three-layer network intrusion detection system (NIDS) combining deterministic traffic rules, a supervised XGBoost classifier with SHAP explanations, and an `IsolationForest` anomaly layer, producing structured Incident Cards with MITRE ATT&CK tags and a Streamlit dashboard.

## Live Demo

**Public Demo:** [https://ai-network-detection.streamlit.app/](https://ai-network-detection.streamlit.app/)

> **Important:** The online demo is replay-only on `fixtures/sample_replay.csv` (500 held-out test flows), isolates alerts, filters, and false-alarm flags per visitor in memory (`st.session_state`), writes nothing to disk, is **not a benchmark**, and was checked on **Python 3.13 only**.

### Dashboard Screenshots

**1. Alerts, Incident Card & SHAP Explanation (`Tab 1: Alerts`)**

![Alerts & Incident Card](docs/images/demo_alerts_card.png)

**2. Traffic Analytics & Incident Timeline (`Tab 2: Analytics`)**

![Analytics](docs/images/demo_analytics.png)

**3. 2017 Benchmark Results & Global SHAP Importance (`Tab 3: Benchmarks`)**

![Benchmarks & SHAP](docs/images/demo_benchmarks_shap.png)

## What It Does

- **Layer 1 (Rules):** Deterministic traffic rules in `configs/rules.yaml`: `R1_BLOCKLIST` (IP blocklist), `R2_PORT_SPREAD` (>50 distinct ports in 10 s -> `PORTSCAN`), `R3_SYN_BURST` (live only, >200 SYN without ACK in 5 s -> `DOS_DDOS`), and `R4_BAD_FLAGS` (live only, malformed TCP flags -> `PORTSCAN`).
- **Layer 2 (Supervised):** `XGBClassifier` (`xgb_depth_10_est_300`, `2.69 MB`, frozen threshold `0.99` across 6 classes: `BENIGN`, `DOS_DDOS`, `PORTSCAN`, `BRUTE_FORCE`, `WEB_ATTACK`, `BOTNET`) trained on 12 `float32` flow features (`derive_features()`).
- **Layer 3 (Anomaly):** `IsolationForest` (`1.43 MB`) trained on `BENIGN` flows and calibrated to 2% validation `BENIGN` FPR (`threshold_2017 = 0.103652`), with optional local `calibrate` (`>= 1000` clean flows).
- **Explainable Incident Cards:** Groups alerts within 60 s into JSONL with MITRE ATT&CK tags (`T1046`, `T1110`, `T1498`/`T1499`, `T1190`), top-3 SHAP `TreeExplainer` or Layer 3 feature deviations, allowlist suppression (`configs/allowlist.yaml`), Markdown export, and local false-alarm feedback (`data/feedback.jsonl`, no auto-retraining).
- **Modes & Context:** Supports `replay` (CSV), `live` (Scapy `AsyncSniffer`, zero packets written to disk), and `calibrate`; extracts DNS/TLS SNI in memory (metadata only, never model features) and checks Nginx/Apache access logs read-only (`WL1_SQLI`, `WL2_PATH_PROBE`, `WL3_FAILED_LOGIN`).
- **Architecture & Flow Rules:** Detailed 3-layer arbitration, 12-feature table, repository layout, and CLI usage are in [docs/architecture.md](docs/architecture.md) and [docs/flow_rules.md](docs/flow_rules.md).

## How to Run

### Setup (Python 3.13 + Pinned Requirements)

```bash
git clone https://github.com/BELYAGOUBIABDELILAH/AI-Network-Detection.git && cd AI-Network-Detection
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Local Replay, Dashboard, Demo & Tests

```bash
python -m src.flow_monitor replay --input fixtures/sample_replay.csv --config configs/config.yaml
streamlit run src/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
streamlit run streamlit_app.py
pytest -v tests/
```

### Live Packet Capture & Local Calibration (Linux/Ubuntu)

Install `libpcap0.8` and disable NIC offloading (`sudo apt-get install -y libpcap0.8 && sudo ethtool -K eth0 gro off lro off`), then run `live` or `calibrate` (see [deploy/README.md](deploy/README.md) for non-root systemd units):

```bash
python -m src.flow_monitor live --interface eth0 --config configs/config.yaml
python -m src.flow_monitor calibrate --interface eth0 --duration 120 --config configs/config.yaml
```

## Key Results & Verification

Detailed pipeline counts, the 11-run validation sweep, test tables, latency, RAM, and checks are in [docs/benchmarks.md](docs/benchmarks.md).

| Split / Configuration | `macro-F1` | `Benign FPR` | Notes |
|---|---:|---:|---|
| Validation (`xgb_depth_10_est_300`, `t=0.99`) | `0.9806` | `0.0026%` | `235,044` unique flows; `PORTSCAN` `F1 = 0.9881` |
| 2017 Test: Layer 2 (`t=0.99`) | `0.9910` | `0.0077%` | `PORTSCAN` `F1 = 0.9825` (`99.53%` recall) |
| 2017 Test: Layers 1 + 2 | `0.9912` | `0.0077%` | `0/41,246` additional attacks from Layer 3 |
| 2017 Test: Full Pipeline (L1 + L2 + L3) | `0.9895` | `1.9871%` | Weighted (`350,011`): `macro-F1 = 0.9921`, `FPR = 2.0983%` |

- **Port-Scan Detection:** The trained supervised model detects port scans too (`F1 = 0.9881`, `98.58%` recall on validation; `F1 = 0.9825`, `99.53%` recall on test alone; `F1 = 0.9836`, `99.76%` recall in the full pipeline); it misses them when `PORTSCAN` is left out of training (`9/422` = `2.13%` flagged as `DOS_DDOS`, with Layer 3 catching `0/413` of the rest).
- **Speed & Memory:** Full live-pipeline burst throughput is `41.71-48.88 flows/sec` (`20.46-23.98 ms/flow`), reflecting single-flow XGBoost inference (`4.80 ms`), single-flow `IsolationForest` scoring (`13.18 ms`, 500-flow measurement), alert SHAP `TreeExplainer` (`9.36 ms`), JSONL writes, and Scapy capture overhead, compared to batch scoring (`34,436-174,030 flows/sec`; fresh-process `VmHWM = 315.63 MB`).
- **Verification:** `43/43` pytest tests passed (`0` failed, `0` skipped) prior to repository cleanup edits, `7/7` `CICFlowMeter` (`13a0615`) loopback parity (`0` mismatches), and fresh-clone rebuilds verified.

## Limitations

1. **Not zero-day detection:** Layer 3 caught `0/41,246` additional attacks in the full pipeline (`22/41,246` standalone, all already caught by Layer 2).
2. **Unseen port scans mostly missed when left out of training:** Layer 2 flagged `9/422` (`2.13%`) as `DOS_DDOS`, and Layer 3 caught `0/413` (`0.00%`) of the rest.
3. **Anomaly layer adds little while causing most false alarms:** Layer 3 standalone has `1.98%` unique / `2.09%` weighted benign FPR (`3,836` / `4,982` FPs), raising full-pipeline benign FPR to `1.99%` unique / `2.10%` weighted vs `0.0077%` / `0.0080%` for Layers 1+2.
4. **Scores are optimistic:** Random splitting shares `(Src IP, Dst IP)` attack bursts across `train` and `test` for `100%` of attack test vectors (`WEB_ATTACK` has only `15` test vectors; `59` ambiguous vectors dropped; `0.99` threshold is very strict).
5. **Speed is limited:** Full live-pipeline burst throughput is `41.71-48.88 flows/sec` due to per-flow capture, inference, SHAP, and JSONL overhead.
6. **Live mode was tested only on Linux loopback (`lo`):** Not validated on a production multi-gigabit NIC.
7. **Online demo is replay-only:** Replays `fixtures/sample_replay.csv` only (not a benchmark) and was checked on Python 3.13 only.
8. **Deferred & scope limits:** Telegram notifications are deferred; aggregate flow stats do not see packet payloads (encrypted DNS/ECH hides SNI; web log rules do not see `POST` bodies); optional CSE-CIC-IDS2018 evaluation was skipped.

## Dataset & References

- **Dataset:** Improved CIC-IDS2017 (`CICIDS2017_improved`, Liu et al., IEEE CNS 2022), generated with `GintsEngelen/CICFlowMeter` (`13a0615` / `55f60ad` era).
- Sharafaldin, Lashkari, Ghorbani (2018), ICISSP: *CIC-IDS2017*.
- Engelen, Rimmer, Joosen (2021), IEEE SPW: *Errors in CIC-IDS2017 and CICFlowMeter*.
- Liu, Engelen, Lynar, Essam, Joosen (2022), IEEE CNS: *Improved datasets*.
- Rosay, Cheval, Carlier, Leroux (2022), ICISSP: *Analysis of CIC-IDS2017*.
- Cantone, Marrocco, Bria (2024), arXiv:2402.10974: *Cross-dataset generalization*.
- Gaspar, Silva, Silva (2024), IEEE Access 12: *LIME and SHAP on a neural network IDS*.
- Boutassetta et al. (2026), arXiv:2601.11998: *Survey of hybrid IDS (concepts only)*.

Author: Belyagoubi Abdelilah,
https://github.com/BELYAGOUBIABDELILAH
