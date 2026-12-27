# Benchmarks, Evaluation Results & Verification

Metrics below come from `artifacts/data_summary.json`, `artifacts/layer2_validation_results.json`, `artifacts/benchmark_results.json`, and dedicated single-flow timing and fresh-process `VmHWM` checks in the Linux test environment.

## 1. Data Pipeline Summary (`artifacts/data_summary.json`)

- **Raw Improved CIC-IDS2017 rows (`5` CSVs):** `2,099,976` (`friday.csv`: `547,557`, `monday.csv`: `371,624`, `thursday.csv`: `362,076`, `tuesday.csv`: `322,078`, `wednesday.csv`: `496,641`)
- **Excluded `insufficient_support`:** `47` (`Infiltration`: `36`, `Heartbleed`: `11`)
- **Dropped non-TCP/UDP:** `2,113` | **Non-IPv4:** `0` | **Invalid or overflow base fields:** `0`
- **Conflict resolution (`>= 95%` rule):** `82` resolved (`PORTSCAN`, dropping `217` minority `BENIGN` rows); **`59` ambiguous `< 95%` vectors dropped** (`5,538` rows: `2,327` `BENIGN`, `3,211` `PORTSCAN`)
- **Exact deduplication:** `525,103` duplicate rows removed (`original_row_count` kept as metadata only)
- **Deduplicated 70/15/15 splits (`seed=42`):**
  - `train = 1,096,870` (`BENIGN`: `904,387`, `DOS_DDOS`: `185,075`, `PORTSCAN`: `1,968`, `BRUTE_FORCE`: `4,852`, `WEB_ATTACK`: `73`, `BOTNET`: `515`)
  - `val = 235,044` (`BENIGN`: `193,797`, `DOS_DDOS`: `39,659`, `PORTSCAN`: `422`, `BRUTE_FORCE`: `1,039`, `WEB_ATTACK`: `16`, `BOTNET`: `111`)
  - `test = 235,044` (`BENIGN`: `193,798`, `DOS_DDOS`: `39,659`, `PORTSCAN`: `422`, `BRUTE_FORCE`: `1,040`, `WEB_ATTACK`: `15`, `BOTNET`: `110`; `350,011` weighted by `original_row_count`)

## 2. Validation Selection (`artifacts/layer2_validation_results.json`)

Across 5 Random Forest runs (`max_depth` in `[10, 15, 20, 25, None]`) and 6 XGBoost runs (`max_depth` in `[6, 8, 10]`, `n_estimators` in `[100, 300]`) evaluated on `val` (`235,044` unique vectors) with `benign FPR <= 1%`:

- **Selected Winner:** **`xgb_depth_10_est_300`** (`max_depth=10`, `n_estimators=300`, `tree_method="hist"`, `2.6883 MB`)
- **Frozen Threshold:** **`0.99`** (very strict)
- **Validation Metrics (`@0.99`):** `macro-F1 = 0.980647`, `benign FPR = 0.002580%` (`5 / 193,797`), minimum class F1 = `0.896552` (`WEB_ATTACK`, support `16`), `PORTSCAN` `F1 = 0.988124` (recall `98.58%`, `416/422`; precision `99.05%`)
- **Reference (`@0.65`):** `macro-F1 = 0.978115`, `benign FPR = 0.013416%`

| Run ID | Size (MB) | Train Time (s) | Best Threshold | Val `macro-F1` | Val `Benign FPR` | `PORTSCAN` F1 | Min Class F1 (`WEB_ATTACK`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rf_depth_10` | `4.6058` | `375.955` | `0.74` | `0.975289` | `0.013932%` | `0.959255` | `0.896552` |
| `rf_depth_15` | `9.7685` | `384.146` | `0.66` | `0.980023` | `0.001548%` | `0.984431` | `0.896552` |
| `rf_depth_20` | `11.2158` | `394.913` | `0.50` | `0.980141` | `0.002580%` | `0.984505` | `0.896552` |
| `rf_depth_25` | `11.2499` | `392.156` | `0.51` | `0.980141` | `0.002580%` | `0.984505` | `0.896552` |
| `rf_depth_none` | `11.2546` | `399.353` | `0.52` | `0.980141` | `0.002580%` | `0.984505` | `0.896552` |
| `xgb_depth_6_est_100` | `1.0136` | `75.601` | `0.99` | `0.980079` | `0.004128%` | `0.984615` | `0.896552` |
| `xgb_depth_6_est_300` | `2.2987` | `185.664` | `0.99` | `0.980434` | `0.003612%` | `0.986951` | `0.896552` |
| `xgb_depth_8_est_100` | `1.1872` | `69.269` | `0.99` | `0.980012` | `0.004644%` | `0.984579` | `0.896552` |
| `xgb_depth_8_est_300` | `2.5228` | `187.379` | `0.95` | `0.980192` | `0.006192%` | `0.985816` | `0.896552` |
| `xgb_depth_10_est_100` | `1.3215` | `69.408` | `0.99` | `0.980434` | `0.003612%` | `0.986951` | `0.896552` |
| **`xgb_depth_10_est_300`** | **`2.6883`** | **`182.914`** | **`0.99`** | **`0.980647`** | **`0.002580%`** | **`0.988124`** | **`0.896552`** |

## 3. 2017 Test Evaluation (`artifacts/benchmark_results.json`)

**Per Unique Vector (`235,044` vectors: `193,798` benign, `41,246` attacks)**

| Pipeline Configuration | `macro-F1` (6-class) | `MCC` | `Benign FPR` | `UNKNOWN` on Attacks |
|---|---:|---:|---:|---:|
| Layer 1 (`R1, R2` only; `R3, R4` live-only) | `0.264598` | `0.072879` | `0.000000%` (`0/193,798`) | `0/41,246` |
| Layer 2 (`xgb_depth_10_est_300`, `t=0.99`) | `0.990980` | `0.999592` | `0.007740%` (`15/193,798`) | `0/41,246` |
| Layer 3 Standalone (`IsolationForest`, `t=0.103652`) | `0.148995` | `-0.028716` | `1.979381%` (`3,836/193,798`) | `22/41,246` (`0.0533%`) |
| Layers 1 + 2 | `0.991178` | `0.999606` | `0.007740%` (`15/193,798`) | `0/41,246` |
| **Full Pipeline (L1 + L2 + L3)** | **`0.989512`** | **`0.947857`** | **`1.987121%` (`3,851/193,798`)** | **`0/41,246`** |

- **`PORTSCAN` test metrics (unique vectors):** Layer 2 alone `F1 = 0.982456` (recall `99.53%`, `420/422`; precision `97.00%`); Full Pipeline `F1 = 0.983645` (recall `99.76%`, `421/422`; precision `97.00%`).

**Weighted by `original_row_count` (`350,011` flows: `238,331` benign, `111,680` attacks)**

| Pipeline Configuration | `macro-F1` (6-class) | `MCC` | `Benign FPR` | `UNKNOWN` on Attacks |
|---|---:|---:|---:|---:|
| Layer 1 (`R1, R2` only; `R3, R4` live-only) | `0.318414` | `0.748895` | `0.000000%` (`0/238,331`) | `0/111,680` |
| Layer 2 (`xgb_depth_10_est_300`, `t=0.99`) | `0.993882` | `0.999811` | `0.007972%` (`19/238,331`) | `0/111,680` |
| Layer 3 Standalone (`IsolationForest`, `t=0.103652`) | `0.133341` | `-0.038572` | `2.090370%` (`4,982/238,331`) | `22/111,680` (`0.0197%`) |
| Layers 1 + 2 | `0.993884` | `0.999817` | `0.007972%` (`19/238,331`) | `0/111,680` |
| **Full Pipeline (L1 + L2 + L3)** | **`0.992123`** | **`0.971492`** | **`2.098342%` (`5,001/238,331`)** | **`0/111,680`** |

- **`PORTSCAN` test metrics (weighted):** Layer 2 alone `F1 = 0.999865` (recall `99.997%`, `70,541/70,543`); Full Pipeline `F1 = 0.999872` (recall `99.999%`, `70,542/70,543`).

## 4. Unseen-Attack Test (`PORTSCAN` Excluded from Training)

An `XGBClassifier` (`max_depth=10`, `n_estimators=300`, `t=0.99`) trained on `1,094,902` rows without `PORTSCAN`:

- **Layer 2 (without `PORTSCAN`):** Flagged **`9/422` (`2.1327%`)** unique `PORTSCAN` test vectors (`9/70,543` = `0.0128%` weighted) as `DOS_DDOS` (`0` as other classes). Benign FPR: `0.001548%` unique (`0.001259%` weighted).
- **Layer 3 (`IsolationForest`):** Caught **`0/413` (`0.00%`)** of the remaining `PORTSCAN` vectors missed by Layer 2 (`0/70,534` weighted), with combined `L2 + L3` benign FPR of `1.980929%` unique (`2.091629%` weighted).

## 5. Inference Latency, Fresh-Process RAM (`VmHWM`), and Burst Throughput

| Benchmark | Single-Flow Mean (ms) | Single-Flow p95 (ms) | Single-Flow Throughput | Batch (`235,044` rows) | Fresh-Process `VmHWM` |
|---|---:|---:|---:|---:|---:|
| `xgb_depth_10_est_300` (production) | `4.8023` | `15.0397` | `208.23 flows/sec` | `34,436.53 flows/sec` (`6.8254 s`) | `315.63 MB` |
| `rf_depth_20` | `33.6112` | `38.0552` | `29.75 flows/sec` | `174,030.36 flows/sec` (`1.3506 s`) | `314.64 MB` |
| `rf_depth_20_onnx` | `0.0564` | `0.0747` | `17,736.16 flows/sec` | `60,927.24 flows/sec` (`3.8578 s`) | `313.42 MB` |

- **`IsolationForest` Single-Flow Scoring (500-flow measurement on `fixtures/sample_replay.csv`):**
  - Pipeline helper `compute_anomaly_scores()` (used per flow in live and replay arbitration): **`13.1822 ms` mean**, **`17.3926 ms` p95** (`75.86 flows/sec`).
  - Raw `-model.decision_function()` alone: `9.8377 ms` mean, `15.7202 ms` p95 (`101.65 flows/sec`).
- **SHAP `TreeExplainer` (`200` alerts):** `0.3314 s` init, `9.3566 ms` mean / `11.0321 ms` p95 per alert.
- **Global SHAP Top Features (`mean |SHAP|`):** `bwd_pkt_len_mean` (`1.6211`), `totlen_bwd_bytes` (`1.3707`), `fwd_pkt_len_mean` (`0.9810`), `tot_bwd_pkts` (`0.8940`), `flow_duration_us` (`0.8052`), `totlen_fwd_bytes` (`0.7639`).
- **Full Live-Pipeline Burst Throughput (Scapy + L1/L2/L3 + single-flow SHAP + JSONL writes):** **`41.71 to 48.88 flows/sec`**:
  - `48.88 flows/sec` (`20.46 ms/flow`) on `1,000` packetized flows (`4,000` packets, 10 reused ports, no `R2`)
  - `41.71 flows/sec` (`23.98 ms/flow`) on `1,000` packetized flows (`4,000` packets, 1,000 distinct ports triggering `R2`)
  - `46.86 flows/sec` (`21.34 ms/flow`) on sequential `fixtures/sample_replay.csv` burst (`500` flows -> `241` alerts, `106` JSONL writes)

*(Note: `artifacts/benchmark_results.json` records `peak_ram_mb_subprocess: 9612.1758` for all three models because `ru_maxrss` inherited container RSS before a separate fresh-process `/proc/self/status` `VmHWM` check measured `315.63 MB`, `314.64 MB`, and `313.42 MB`.)*

## 6. Verification & Checks

- **Fresh-Clone Rebuild:** Cloned into a clean Linux directory (`Python 3.13.18`, `libpcap0.8`, all 14 pinned packages) and rebuilt data splits, models, and benchmarks from scratch (`train=1,096,870`, `val=235,044`, `test=235,044`). Split artifacts matched byte-for-byte and test metrics reproduced with zero drift. A fresh-clone check without `data/` also confirmed `streamlit_app.py` starts and renders with zero disk writes (`AppTest VmHWM: 413,736 kB`, headless server `VmHWM: 66,560 kB`).
- **Automated Test Suite (`pytest -v tests/`):** **`43/43` passed** (`0` failed, `0` skipped) covering the data pipeline, schema enforcement, Layer 1/2/3 detection, Incident Card export/allowlist/MITRE/feedback, live packet dissection in fresh subprocesses, DNS/SNI extraction, web access log detection, and `streamlit_app.py`. *(Note: after file cleanup edits, the suite has not been re-run on Windows.)*
- **`CICFlowMeter` `13a0615` Parity Test:** Built `GintsEngelen/CICFlowMeter` commit `13a061520b862d605eea746c79ca4033b30d98fc` on Linux and ran loopback traffic (HTTP, failed TCP RST, UDP loopback, `>120 s` TCP continuation, and `>120 s` UDP new-flow reset): **`7/7` flows matched with `0` mismatches** (`dur_diff = 0 us`).
- **Leakage Audit:** Verified `0` shared `row_id` and `0` shared 12-feature `float32` vectors across `train`, `val`, and `test`, and `0` metadata columns in model inputs (`feature_names_in_`). Also measured session/burst sharing across random splits (`100.00%` of attack test vectors share `(Src IP, Dst IP)` with same-class `train` vectors).
- **Standalone CLI Checks:**
  - `python -m src.flow_monitor live` on Linux loopback (`lo`): `RC=0`, `processed_packets=301`, `ignored_packets=0`, `dropped_packets=0`, `flows_processed=25`, `packets_written_to_disk=0`, `0` `.pcap*` files written.
  - `python -m src.flow_monitor calibrate` on Linux loopback (`lo`): dissected `20` flows and refused with `RC=1` (`ERROR: Calibration refused: at least 1000 clean flows are required, got 20.`).
  - `python -m src.flow_monitor replay` on `fixtures/sample_replay.csv`: `500` flows -> `241` alerts (`L1: 1`, `L2: 238`, `L3: 2`), `74` active incidents (`106` grouped JSONL records).

Author: Belyagoubi Abdelilah,
https://github.com/BELYAGOUBIABDELILAH
