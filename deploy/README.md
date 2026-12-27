# Deployment Guide (Ubuntu Linux, Python 3.13 + `uv`)

## 1. OS Dependencies (`libpcap0.8`), Service User, and Python 3.13 Setup

Install `libpcap0.8` so Scapy `AsyncSniffer` can compile BPF filters (`ip and (tcp or udp)`). On Ubuntu 24.04+, `apt-get` resolves `libpcap0.8` to `libpcap0.8t64`.

```bash
sudo apt-get update && sudo apt-get install -y libpcap0.8
sudo useradd --system --no-create-home --shell /usr/sbin/nologin ai-ids
cd /opt/ai-network-ids
uv python install 3.13
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
sudo chown -R ai-ids:ai-ids /opt/ai-network-ids/data
```

## 2. Disable NIC Hardware Offloading (`GRO` / `LRO`)

Network offloading (`GRO`, `LRO`) merges incoming packets in the kernel or NIC before Scapy reads them, which changes packet counts, byte totals, and inter-arrival times. Disable GRO and LRO on the monitored interface (replace `eth0` with your interface name from `ip -br link`):

```bash
sudo ethtool -K eth0 gro off lro off
# Verify:
ethtool -k eth0 | grep -E "generic-receive-offload|large-receive-offload"
```

## 3. Install and Enable Systemd Services

```bash
sudo cp deploy/ai-ids-monitor.service /etc/systemd/system/
sudo cp deploy/ai-ids-dashboard.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-ids-monitor.service ai-ids-dashboard.service
```

**Security notes:**
- Both services run as the same `ai-ids` user with `ReadWritePaths=/opt/ai-network-ids/data` (with `ProtectHome=true`, `PrivateDevices=true`, `ProtectSystem=strict`, `PrivateTmp=true`, and `NoNewPrivileges=true`). Separate the service users if the dashboard should not have write access to live monitor outputs.
- Model files under `artifacts/models/*.joblib` use Python `pickle` serialization (`joblib.load`) and must only be loaded from trusted sources.

## 4. Access the Dashboard via SSH Tunnel

The dashboard binds only to `127.0.0.1:8501`. Forward it to your workstation over SSH:

```bash
ssh -L 8501:localhost:8501 user@your-host
```

Then open `http://localhost:8501`.

## 5. Local Anomaly Threshold Calibration

Capture at least `1000` clean baseline flows before changing `calibration.threshold_mode` from `"2017"` to `"local"` in `configs/config.yaml`:

```bash
sudo -u ai-ids /opt/ai-network-ids/.venv/bin/python -m src.flow_monitor calibrate --interface eth0 --duration 120 --config /opt/ai-network-ids/configs/config.yaml
```

Author: Belyagoubi Abdelilah,
https://github.com/BELYAGOUBIABDELILAH
