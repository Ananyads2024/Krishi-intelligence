from __future__ import annotations

import os
import sys
import time
import json
import subprocess
import urllib.request
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    print("Starting uvicorn server on 127.0.0.1:8000...")
    # Use DEVNULL for uvicorn logs to avoid OS pipe buffer deadlock
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        health_data = None
        for attempt in range(25):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                    if resp.status == 200:
                        health_data = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                pass

        if health_data is None:
            print("FAILED to connect to server on 127.0.0.1:8000")
            sys.exit(1)

        print("=" * 60)
        print("GET http://127.0.0.1:8000/health JSON OUTPUT:")
        print("=" * 60)
        print(json.dumps(health_data, indent=2))
        print()

        print("=" * 60)
        print("RUNNING SMOKE TEST (tests/smoke_test_cnn.py):")
        print("=" * 60)
        sys.stdout.flush()

        res = subprocess.run([sys.executable, "tests/smoke_test_cnn.py"], text=True)
        if res.returncode != 0:
            sys.exit(res.returncode)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

if __name__ == "__main__":
    main()
