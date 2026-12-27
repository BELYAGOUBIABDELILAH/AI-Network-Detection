# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Public Replay-Only Demo Entrypoint for Streamlit Community Cloud."""

from __future__ import annotations

from pathlib import Path
import sys

PROJ_ROOT = Path(__file__).resolve().parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.dashboard import render_public_demo

if __name__ == "__main__":
    render_public_demo(PROJ_ROOT)
