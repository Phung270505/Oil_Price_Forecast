"""
Launch the Streamlit web UI from source or a PyInstaller-built executable.
This keeps paths stable, forces production mode, and opens the browser for you.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

from streamlit.web import cli as stcli

PORT_ENV = "OIL_FORECAST_PORT"


def _app_dir() -> Path:
    """
    Return the directory where gui_app.py and the data folders live.
    When frozen with PyInstaller, sys._MEIPASS points to the extracted bundle.
    """
    if getattr(sys, "frozen", False):
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return bundle_dir
    return Path(__file__).resolve().parent


def _open_browser(port: int) -> None:
    """Open the app in the default browser after Streamlit spins up."""
    url = f"http://localhost:{port}"

    def _go() -> None:
        time.sleep(1.5)
        try:
            webbrowser.open(url, new=1)
        except Exception:
            pass

    threading.Thread(target=_go, daemon=True).start()


def main() -> int:
    app_dir = _app_dir()
    gui_path = app_dir / "gui_app.py"
    if not gui_path.exists():
        raise FileNotFoundError(f"Cannot locate gui_app.py at {gui_path}")

    # Keep working dir next to bundled data (models_*, prepared_data_*).
    os.chdir(app_dir)

    # Let the port be overridden via env; default matches Streamlit (8501).
    port = int(os.environ.get(PORT_ENV, "8501"))

    # Avoid the dev-mode/port assertion and skip anonymous telemetry.
    os.environ.setdefault("STREAMLIT_GLOBAL_DEVELOPMENTMODE", "false")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHERUSAGESTATS", "false")

    # Run Streamlit programmatically.
    sys.argv = [
        "streamlit",
        "run",
        str(gui_path),
        f"--server.port={port}",
        "--server.headless=true",
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
    ]

    _open_browser(port)
    return stcli.main()


if __name__ == "__main__":
    sys.exit(main())
