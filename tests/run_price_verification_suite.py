from __future__ import annotations

import os
import sys
import time
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

def main():
    os.chdir(ROOT_DIR)

    # 1. Run Step 0 (tests/check_date_alignment.py)
    print("=" * 70)
    print("RUNNING STEP 0: tests/check_date_alignment.py")
    print("=" * 70)
    sys.stdout.flush()
    res0 = subprocess.run([sys.executable, "tests/check_date_alignment.py"], text=True)
    if res0.returncode != 0:
        print("[ERROR] Step 0 failed!")
        sys.exit(res0.returncode)

    print("\n" + "=" * 70)
    print("STARTING SERVER ON 127.0.0.1:8000")
    print("=" * 70)
    sys.stdout.flush()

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

        print("\n" + "=" * 70)
        print("GET http://127.0.0.1:8000/health JSON OUTPUT:")
        print("=" * 70)
        print(json.dumps(health_data, indent=2))
        print()

        # 2. Run Step 4 (tests/verify_price_models.py)
        print("=" * 70)
        print("RUNNING STEP 4: tests/verify_price_models.py")
        print("=" * 70)
        sys.stdout.flush()
        res4 = subprocess.run([sys.executable, "tests/verify_price_models.py"], text=True)

        # 3. Fetch full JSON response for tomato
        print("\n" + "=" * 70)
        print("FULL JSON RESPONSE FOR TOMATO (GET /api/v1/price/forecast/tomato):")
        print("=" * 70)
        req = urllib.request.Request("http://127.0.0.1:8000/api/v1/price/forecast/tomato", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            tomato_json = json.loads(resp.read().decode("utf-8"))
        print(json.dumps(tomato_json, indent=2))
        print()

        if res4.returncode != 0:
            sys.exit(res4.returncode)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

if __name__ == "__main__":
    main()
