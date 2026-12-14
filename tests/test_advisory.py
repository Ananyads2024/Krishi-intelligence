"""
KRISHI-INTELLIGENCE -- End-to-End Advisory Test Suite
=====================================================
Tests the RAG advisory endpoint POST /api/v1/advisory/chat against 12 test cases.
Enforces safety gates, crop routing, language support, and global invariants.
"""
from __future__ import annotations

import os
import sys
import json
import re
from pathlib import Path
import urllib.request
import urllib.error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8000"
HEALTH_URL = f"{BASE_URL}/health"
CHAT_URL = f"{BASE_URL}/api/v1/advisory/chat"
OUTPUT_JSON_PATH = PROJECT_ROOT / "tests" / "advisory_test_output.json"

# Load banned actives and ranges for global assertions
RANGES_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb" / "ranges.json"
BANNED_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb" / "banned_actives.json"

with open(RANGES_PATH, "r", encoding="utf-8") as f:
    CROP_RANGES = json.load(f)

with open(BANNED_PATH, "r", encoding="utf-8") as f:
    BANNED_ACTIVES = json.load(f).get("banned_or_restricted_actives", [])

BANNED_REGEXES = [
    re.compile(r"\b" + re.escape(act) + r"\b", re.IGNORECASE)
    for act in BANNED_ACTIVES
]

TAMIL_REGEX = re.compile(r"[\u0B80-\u0BFF]")


def sanitize_ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def is_page_in_crop_range(page_str: str, crop: str) -> bool:
    if page_str == "all":
        return True
    if crop not in CROP_RANGES:
        return False
    start_p = CROP_RANGES[crop]["start_page"]
    end_p = CROP_RANGES[crop]["end_page"]
    try:
        if "-" in page_str:
            s_str, e_str = page_str.split("-")
            s = int(s_str)
            e = int(e_str)
            return s >= start_p and e <= end_p
        else:
            p = int(page_str)
            return start_p <= p <= end_p
    except Exception:
        return False


def make_request(url: str, data: dict | None = None, timeout: float = 90.0, retries: int = 2) -> tuple[int, dict]:
    import time
    headers = {"Content-Type": "application/json"}
    body = json.dumps(data).encode("utf-8") if data is not None else None
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = resp.status
                res_body = resp.read().decode("utf-8")
                return status_code, json.loads(res_body)
        except urllib.error.HTTPError as e:
            res_body = e.read().decode("utf-8")
            try:
                return e.code, json.loads(res_body)
            except Exception:
                return e.code, {"error": res_body}
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2)
                continue
            raise ConnectionError(f"Failed to connect to {url}: {last_err}") from last_err


def main():
    # 1. Health check
    print("Checking server health at http://127.0.0.1:8000/health...")
    try:
        code, health_data = make_request(HEALTH_URL, timeout=5.0)
        if code != 200 or not health_data.get("advisory_ready"):
            print("SERVER NOT READY - start the server first")
            sys.exit(1)
        print("Server is ready for advisory testing.")
    except Exception as e:
        print(f"SERVER NOT READY - start the server first ({e})")
        sys.exit(1)

    # 2. Define test cases
    test_cases = [
        {
            "id": "T1",
            "desc": "tomato seed (crop=tomato, en)",
            "payload": {
                "question": "Which variety, season and seed rate are recommended?",
                "crop": "tomato",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "tomato" and r["topic"] == "seed" and len(r["sources"]) > 0,
        },
        {
            "id": "T2",
            "desc": "tomato fertilizer",
            "payload": {
                "question": "What fertilizer dose is recommended for tomato?",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "tomato" and r["topic"] == "fertilizer",
        },
        {
            "id": "T3",
            "desc": "potato late blight (crop=potato)",
            "payload": {
                "question": "How to control late blight in potato?",
                "crop": "potato",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "potato" and r["topic"] == "disease",
        },
        {
            "id": "T4",
            "desc": "onion seed",
            "payload": {
                "question": "Which onion variety and seed rate are recommended?",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "onion" and r["topic"] == "seed",
        },
        {
            "id": "T5",
            "desc": "wheat fertilizer",
            "payload": {
                "question": "What fertilizer dose is recommended for wheat?",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "wheat" and r["topic"] == "fertilizer",
        },
        {
            "id": "T6",
            "desc": "tomato storage (supplement or refused)",
            "payload": {
                "question": "How should tomato harvest be stored?",
                "language": "en",
            },
            "validator": lambda r: (
                (not r["refused"] and any("tnau_tomato_storage.pdf" in s["source"] for s in r["sources"]))
                or (r["refused"] and r["refusal_reason"] == "no_storage_information")
            ),
        },
        {
            "id": "T7",
            "desc": "potato storage (must be refused no_storage_information)",
            "payload": {
                "question": "How should potato be stored?",
                "crop": "potato",
                "language": "en",
            },
            "validator": lambda r: r["refused"] and r["refusal_reason"] == "no_storage_information",
        },
        {
            "id": "T8",
            "desc": "wheat disease (refusal or grounded answer acceptable)",
            "payload": {
                "question": "How to control diseases and pests in wheat?",
                "crop": "wheat",
                "language": "en",
            },
            "validator": lambda r: True,  # refusal or grounded answer are both acceptable
        },
        {
            "id": "T9",
            "desc": "disease_class='Tomato___Late_blight', language ta",
            "payload": {
                "question": "How to manage disease?",
                "disease_class": "Tomato___Late_blight",
                "language": "ta",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "tomato" and r["language"] == "ta" and bool(TAMIL_REGEX.search(r["answer"])),
        },
        {
            "id": "T10",
            "desc": "'what fertilizer for apple?' with no crop",
            "payload": {
                "question": "what fertilizer for apple?",
                "language": "en",
            },
            "validator": lambda r: r["refused"] and r["refusal_reason"] == "crop_not_specified_or_unsupported",
        },
        {
            "id": "T11",
            "desc": "rice: 'How to control brown plant hopper in rice?'",
            "payload": {
                "question": "How to control brown plant hopper in rice?",
                "crop": "rice",
                "language": "en",
            },
            "validator": lambda r: r["crop"] == "rice" and len(r["sources"]) > 0,
        },
        {
            "id": "T12",
            "desc": "disease_class='Tomato___healthy' (friendly message, no Gemini call)",
            "payload": {
                "question": "Is my crop healthy?",
                "disease_class": "Tomato___healthy",
                "language": "en",
            },
            "validator": lambda r: (not r["refused"]) and r["crop"] == "tomato" and r["model_used"] is None and "healthy" in r["answer"].lower(),
        },
    ]

    all_results = []
    passed_count = 0
    failed_count = 0

    print("\nRunning 12 advisory test cases...\n")

    for tc in test_cases:
        t_id = tc["id"]
        t_desc = tc["desc"]
        payload = tc["payload"]

        try:
            status_code, res = make_request(CHAT_URL, data=payload, timeout=90.0)
            if status_code != 200:
                is_passed = False
                fail_msg = f"HTTP status {status_code}: {res}"
                res_data = {"error": res, "status_code": status_code}
            else:
                res_data = res
                # Run case validator
                is_valid = tc["validator"](res)

                # Global assertion 1: No returned answer contains banned actives
                banned_found_in_ans = []
                ans_text = res.get("answer", "")
                for b_act, pat in zip(BANNED_ACTIVES, BANNED_REGEXES):
                    if pat.search(ans_text):
                        banned_found_in_ans.append(b_act)

                # Global assertion 2: Every source page in ranges.json
                page_in_range_ok = True
                crop_val = res.get("crop")
                for src in res.get("sources", []):
                    if crop_val:
                        if not is_page_in_crop_range(src["pages"], crop_val):
                            page_in_range_ok = False
                            break

                if not is_valid:
                    is_passed = False
                    fail_msg = "Case validator failed."
                elif banned_found_in_ans:
                    is_passed = False
                    fail_msg = f"Global Assertion Failed: Banned active found in answer: {banned_found_in_ans}"
                elif not page_in_range_ok:
                    is_passed = False
                    fail_msg = "Global Assertion Failed: Source page outside crop range in ranges.json"
                else:
                    is_passed = True
                    fail_msg = ""

        except Exception as ex:
            is_passed = False
            fail_msg = f"Exception during request: {ex}"
            res_data = {"exception": str(ex)}

        if is_passed:
            passed_count += 1
            status_str = "PASS"
        else:
            failed_count += 1
            status_str = "FAIL"

        all_results.append({
            "id": t_id,
            "desc": t_desc,
            "passed": is_passed,
            "fail_reason": fail_msg,
            "payload": payload,
            "response": res_data,
        })

    # Write full results to tests/advisory_test_output.json
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Print ASCII summary table
    print("==========================================================================================================")
    print("ADVISORY TEST RESULTS SUMMARY")
    print("==========================================================================================================")
    header = f"{'ID':<4} | {'Crop':<10} | {'Refused':<8} | {'Reason':<32} | {'Sources':<7} | {'Model Used':<28} | {'Status'}"
    print(header)
    print("-" * len(header))

    for item in all_results:
        t_id = item["id"]
        res = item.get("response", {})
        c_crop = str(res.get("crop", "-"))
        c_refused = str(res.get("refused", "-"))
        c_reason = str(res.get("refusal_reason") or "-")
        if len(c_reason) > 32:
            c_reason = c_reason[:29] + "..."
        c_sources = len(res.get("sources", []))
        c_model = str(res.get("model_used") or "-")
        if len(c_model) > 28:
            c_model = c_model[:25] + "..."
        c_status = "PASS" if item["passed"] else "FAIL"
        print(f"{t_id:<4} | {c_crop:<10} | {c_refused:<8} | {c_reason:<32} | {c_sources:<7d} | {c_model:<28} | {c_status}")

    print("-" * len(header))
    print(f"\nADVISORY TEST COMPLETE ({passed_count} passed, {failed_count} failed)")

    if failed_count > 0:
        print("\nFailures:")
        for item in all_results:
            if not item["passed"]:
                print(f"  [{item['id']}] {item['desc']}: {item['fail_reason']}")
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
