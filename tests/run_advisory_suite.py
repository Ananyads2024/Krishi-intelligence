"""
Runner for Part 0 build, server lifecycle, and Part 3 advisory tests.
"""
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

    # 1. Run Part 0 build
    print("=" * 80)
    print("PART 0: RUNNING PREPROCESSING/BUILD_CROP_KB.PY")
    print("=" * 80)
    sys.stdout.flush()

    res_build = subprocess.run([sys.executable, "preprocessing/build_crop_kb.py"], text=True)
    if res_build.returncode != 0:
        print(f"[ERROR] Build failed with code {res_build.returncode}")
        sys.exit(res_build.returncode)

    print("\n" + "=" * 80)
    print("STARTING UVICORN SERVER ON 127.0.0.1:8000")
    print("=" * 80)
    sys.stdout.flush()

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        health_data = None
        for attempt in range(30):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("advisory_ready"):
                            health_data = data
                            break
            except Exception:
                pass

        if health_data is None:
            print("FAILED to connect to server on 127.0.0.1:8000 or advisory_ready is False.")
            sys.exit(1)

        print("\n" + "=" * 80)
        print("GET http://127.0.0.1:8000/health RESPONSE:")
        print("=" * 80)
        print(json.dumps(health_data, indent=2))
        print()

        # 2. Run Advisory Tests
        print("=" * 80)
        print("RUNNING ADVISORY TEST SUITE: tests/test_advisory.py")
        print("=" * 80)
        sys.stdout.flush()

        res_test = subprocess.run([sys.executable, "tests/test_advisory.py"], text=True)

        # 3. Read tests/advisory_test_output.json and export T1, T3, T9 full answers
        output_json_path = ROOT_DIR / "tests" / "advisory_test_output.json"
        if output_json_path.exists():
            with open(output_json_path, "r", encoding="utf-8") as f:
                test_results = json.load(f)

            t_export_path = ROOT_DIR / "tests" / "t1_t3_t9_answers.txt"
            t_map = {item["id"]: item for item in test_results}

            with open(t_export_path, "w", encoding="utf-8") as f_out:
                for tid in ["T1", "T3", "T9"]:
                    if tid in t_map:
                        item = t_map[tid]
                        f_out.write(f"================================================================================\n")
                        f_out.write(f"CASE {tid}: {item.get('desc')}\n")
                        f_out.write(f"Payload: {json.dumps(item.get('payload'), ensure_ascii=False)}\n")
                        f_out.write(f"Model Used: {item.get('response', {}).get('model_used')}\n")
                        f_out.write(f"Sources Count: {len(item.get('response', {}).get('sources', []))}\n")
                        f_out.write(f"--------------------------------------------------------------------------------\n")
                        f_out.write(f"FULL ANSWER:\n")
                        f_out.write(f"{item.get('response', {}).get('answer', '')}\n")
                        f_out.write(f"================================================================================\n\n")

            print(f"\nWrote full UTF-8 answer text of T1, T3, and T9 to {t_export_path}")

        if res_test.returncode != 0:
            sys.exit(res_test.returncode)

    finally:
        print("\nStopping uvicorn server...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        print("Server stopped.")


if __name__ == "__main__":
    main()
