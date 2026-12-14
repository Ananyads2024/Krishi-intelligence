from __future__ import annotations

import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import base64
import json
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.request

HEALTH_URL = "http://127.0.0.1:8000/health"
API_URL = "http://127.0.0.1:8000/api/v1/disease/predict"
PLANTVILLAGE_ROOT = Path("data/raw/plantvillage")
SEED = 42
SAMPLES_PER_CLASS = 5
VALID_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def check_server_health():
    """
    Call GET http://127.0.0.1:8000/health with a 5-second timeout.
    If unreachable or cnn_loaded is not true, print message and exit with code 1.
    """
    try:
        req = urllib.request.Request(HEALTH_URL, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                print("SERVER NOT READY - start the server and place best_model.pth first")
                sys.exit(1)
            data = json.loads(resp.read().decode("utf-8"))
            if not data.get("cnn_loaded", False):
                print("SERVER NOT READY - start the server and place best_model.pth first")
                sys.exit(1)
            return data
    except Exception:
        print("SERVER NOT READY - start the server and place best_model.pth first")
        sys.exit(1)


def find_38_class_folder(base_dir: Path) -> Path:
    if not base_dir.exists():
        raise FileNotFoundError(f"PlantVillage base dir does not exist: {base_dir}")
    candidates = [base_dir, *[p for p in base_dir.rglob("*") if p.is_dir()]]
    for p in candidates:
        subdirs = [d for d in p.iterdir() if d.is_dir()]
        if len(subdirs) == 38:
            return p
    raise FileNotFoundError(f"Could not find a directory containing exactly 38 class folders inside {base_dir}")


def send_predict_request(image_bytes: bytes) -> tuple[dict | None, float]:
    """
    Time each request with time.perf_counter() around the HTTP call only.
    Returns (response_dict, duration_seconds) or (None, 0.0) on failure.
    """
    b64_str = base64.b64encode(image_bytes).decode("utf-8")
    payload = json.dumps({"image_b64": b64_str}).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            duration = time.perf_counter() - t0
            if resp.status != 200:
                return None, duration
            raw_body = resp.read().decode("utf-8")
            data = json.loads(raw_body)
            # Validate required fields
            if "predictions" not in data or not isinstance(data["predictions"], list):
                return None, duration
            if len(data["predictions"]) == 0:
                return None, duration
            if "heatmap_base64" not in data or "low_confidence" not in data:
                return None, duration
            return data, duration
    except Exception:
        duration = time.perf_counter() - t0
        return None, duration


def run_smoke_test():
    # Pre-flight check: health endpoint
    check_server_health()

    dataset_dir = find_38_class_folder(PLANTVILLAGE_ROOT)
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])

    rng = random.Random(SEED)

    total_images = 0
    successful_requests = 0
    failed_requests = 0
    top1_correct = 0
    top3_correct = 0
    low_confidence_count = 0
    latencies = []
    class_stats = {}

    for cdir in class_dirs:
        cname = cdir.name
        all_imgs = sorted([p for p in cdir.iterdir() if p.suffix in VALID_EXTS])
        if len(all_imgs) < SAMPLES_PER_CLASS:
            sampled = all_imgs
        else:
            sampled = rng.sample(all_imgs, SAMPLES_PER_CLASS)

        class_stats[cname] = {
            "total": 0,
            "success": 0,
            "top1": 0,
            "top3": 0,
            "low_conf": 0,
        }

        for img_path in sampled:
            total_images += 1
            class_stats[cname]["total"] += 1
            with open(img_path, "rb") as f:
                img_bytes = f.read()

            data, latency = send_predict_request(img_bytes)
            if data is None:
                failed_requests += 1
                continue

            successful_requests += 1
            class_stats[cname]["success"] += 1
            latencies.append(latency)

            preds = data["predictions"]
            top1_pred = preds[0].get("class_name", "")
            top3_preds = [p.get("class_name", "") for p in preds[:3]]
            is_low_conf = data.get("low_confidence", False)

            if is_low_conf:
                low_confidence_count += 1
                class_stats[cname]["low_conf"] += 1

            if top1_pred == cname:
                top1_correct += 1
                class_stats[cname]["top1"] += 1

            if cname in top3_preds:
                top3_correct += 1
                class_stats[cname]["top3"] += 1

    print("=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)
    print(f"Total requests sent        : {total_images}")
    print(f"Successful requests: {successful_requests} of {total_images}")
    print(f"Failed requests: {failed_requests}")

    if successful_requests > 0:
        top1_acc = (top1_correct / successful_requests * 100)
        top3_acc = (top3_correct / successful_requests * 100)
        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0

        sorted_classes = sorted(
            class_stats.items(),
            key=lambda x: (x[1]["top1"] / x[1]["success"] if x[1]["success"] else 0.0, x[0])
        )
        worst_5 = sorted_classes[:5]

        print(f"Overall Top-1 Accuracy     : {top1_acc:.2f}% ({top1_correct}/{successful_requests})")
        print(f"Overall Top-3 Accuracy     : {top3_acc:.2f}% ({top3_correct}/{successful_requests})")
        print(f"Low confidence flags       : {low_confidence_count}")
        print(f"Average seconds per request: {avg_latency:.4f}s")
        print("-" * 60)
        print("5 Worst Classes (Top-1 Accuracy):")
        for name, stat in worst_5:
            denom = stat["success"]
            acc = (stat["top1"] / denom * 100) if denom > 0 else 0.0
            print(f"  - {name}: {acc:.1f}% ({stat['top1']}/{denom}), Top-3: {stat['top3']}/{denom}, LowConf: {stat['low_conf']}")

    if failed_requests > 0:
        print("=" * 60)
        print("SMOKE TEST INCOMPLETE")
        sys.exit(1)
    else:
        print("=" * 60)
        print("SMOKE TEST COMPLETE")
        sys.exit(0)


if __name__ == "__main__":
    run_smoke_test()
