"""Headless Edge visual audit across all 4 workspaces (desktop 1440x1200 + mobile 390x844)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EDGE_PATH = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
OUT_DIR = REPO_ROOT / "data" / "ui_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError("Server failed to start")


def capture(url: str, dest: pathlib.Path, width: int, height: int) -> None:
    with tempfile.TemporaryDirectory() as tmp_profile:
        cmd = [
            str(EDGE_PATH),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={tmp_profile}",
            f"--window-size={width},{height}",
            "--virtual-time-budget=6000",
            f"--screenshot={dest}",
            url,
        ]
        subprocess.run(cmd, check=True, timeout=30)


def main() -> None:
    if not EDGE_PATH.exists():
        raise FileNotFoundError(f"Edge not found at {EDGE_PATH}")

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8765"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_server("http://127.0.0.1:8765/api/health")
        captures = [
            ("studio_desktop.png", "http://127.0.0.1:8765/#studio", 1440, 1400),
            ("arena_desktop.png", "http://127.0.0.1:8765/#arena", 1440, 1100),
            ("curves_desktop.png", "http://127.0.0.1:8765/#curves", 1440, 1100),
            ("audit_desktop.png", "http://127.0.0.1:8765/#audit", 1440, 1100),
            ("studio_mobile.png", "http://127.0.0.1:8765/#studio", 390, 900),
        ]
        for fname, url, w, h in captures:
            dest = OUT_DIR / fname
            capture(url, dest, w, h)
            print(f"Captured {dest} ({dest.stat().st_size} bytes)")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
