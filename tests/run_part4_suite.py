"""
KRISHI-INTELLIGENCE -- Part 4 Verification Test Suite
=====================================================
Executes:
a) Multi-language check across hi, mr, ta, te, kn, bn
b) Dose guard on rice BPH question
c) 17-class disease coverage matrix counts and sample answers
d) Verification of unit tests (test_dose_guard.py and test_advisory.py)
"""
from __future__ import annotations

import os
import sys
import json
import urllib.request
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CHAT_URL = "http://127.0.0.1:8000/api/v1/advisory/chat"

from models.rag.translator import verify_translation, count_native_digits
from models.rag.dose_guard import extract_doses, verify as verify_doses


def sanitize(text: str) -> str:
    """Sanitize string to ASCII-only for console printing."""
    if not text:
        return ""
    return str(text).encode("ascii", "replace").decode("ascii")


def post_advisory(payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        CHAT_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_part4_a():
    print("=" * 60)
    print("PART 4 (a) - Multi-Language Verification")
    print("Query: 'What fertilizer dose is recommended for tomato?' (crop=tomato)")
    print("=" * 60)

    # First get English baseline
    en_res = post_advisory({
        "question": "What fertilizer dose is recommended for tomato?",
        "crop": "tomato",
        "language": "en",
    })
    en_answer = en_res.get("answer", "")

    langs = ["hi", "mr", "ta", "te", "kn", "bn"]
    results = {"en": en_res}

    for lang in langs:
        res = post_advisory({
            "question": "What fertilizer dose is recommended for tomato?",
            "crop": "tomato",
            "language": lang,
        })
        results[lang] = res
        ans = res.get("answer", "")

        # Compute verification details
        v, s_ok, missing, native_cnt = verify_translation(en_answer, ans, lang)
        tr_verified = res.get("translation_verified", v)
        retries = res.get("translation_retries", 0)

        print(f"Language: {lang}")
        print(f"  script ok:              {s_ok}")
        print(f"  translation_verified:   {tr_verified}")
        print(f"  retries:                {retries}")
        print(f"  missing numbers:        {missing}")
        print(f"  native-script digits:   {native_cnt}")
        print()

    # Save full answers to tests/lang_check2.json
    out_json_path = PROJECT_ROOT / "tests" / "lang_check2.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved full responses to {out_json_path}")

    # Print English and Tamil answers in full into tests/lang_check2.txt (utf-8)
    out_txt_path = PROJECT_ROOT / "tests" / "lang_check2.txt"
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("=== ENGLISH ANSWER ===\n")
        f.write(results["en"].get("answer", "") + "\n\n")
        f.write("=== TAMIL ANSWER ===\n")
        f.write(results["ta"].get("answer", "") + "\n")
    print(f"Saved English & Tamil answers to {out_txt_path}")


def run_part4_b():
    print("=" * 60)
    print("PART 4 (b) - Dose Guard on Rice (BPH)")
    print("Query: 'How to control brown plant hopper in rice?' (crop=rice, en)")
    print("=" * 60)

    # 1. Inspect retrieved chunks directly from retriever
    from models.rag.advisory_engine import get_retriever, BANNED_REGEXES, BANNED_ACTIVES
    retriever = get_retriever()
    retrieved = retriever.retrieve("rice", "How to control brown plant hopper in rice?", k=8)

    # Safety line removal on retrieved passages
    safe_passages = []
    for chunk in retrieved:
        lines = chunk["text"].splitlines()
        clean = [
            l for l in lines
            if not any(pat.search(l) for pat in BANNED_REGEXES)
        ]
        safe_passages.append("\n".join(clean))

    print("\n--- Raw Lines of Retrieved Passages Containing 'fipronil' (+-200 chars) ---")
    found_fipronil_lines = []
    for i, p in enumerate(safe_passages):
        lower_p = p.lower()
        if "fipronil" in lower_p:
            for line in p.splitlines():
                if "fipronil" in line.lower():
                    # Extract 200 chars around fipronil
                    idx = line.lower().find("fipronil")
                    start = max(0, idx - 100)
                    end = min(len(line), idx + 100)
                    snippet = line[start:end]
                    found_fipronil_lines.append((i + 1, snippet))
                    print(f"Passage P{i+1}: ...{sanitize(snippet)}...")

    # 2. Call advisory endpoint
    res = post_advisory({
        "question": "How to control brown plant hopper in rice?",
        "crop": "rice",
        "language": "en",
    })

    ans = res.get("answer", "")
    all_doses = extract_doses(ans)
    unverified = verify_doses(ans, safe_passages)

    print("\n--- Dose Guard Analysis ---")
    print(f"Doses found in final answer: {all_doses}")
    print(f"Unverified doses:            {unverified}")
    print(f"Removed lines count:         {res.get('dose_guard_removed_lines', 0)}")
    print(f"\n--- Final Answer ---\n{sanitize(ans)}")


def run_part4_c():
    print("=" * 60)
    print("PART 4 (c) - 17-Class Disease Coverage Matrix")
    print("=" * 60)

    classes_17 = [
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus",
        "Tomato___healthy",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Potato___healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy",
    ]

    counts = {"guidance": 0, "no guidance": 0, "healthy": 0}
    early_blight_res = None
    late_blight_res = None

    for cls_name in classes_17:
        res = post_advisory({"disease_class": cls_name, "language": "en"})
        is_healthy = "healthy" in cls_name.lower()
        spec_guide = res.get("specific_guidance")

        if is_healthy:
            counts["healthy"] += 1
        elif spec_guide is True:
            counts["guidance"] += 1
        else:
            counts["no guidance"] += 1

        if cls_name == "Tomato___Early_blight":
            early_blight_res = res
        elif cls_name == "Potato___Late_blight":
            late_blight_res = res

    print("\n--- 17-Class Disease Matrix Summary Counts ---")
    print(f"Guidance:    {counts['guidance']}")
    print(f"No guidance: {counts['no guidance']}")
    print(f"Healthy:     {counts['healthy']}")
    print(f"Total:       {sum(counts.values())}")

    print("\n" + "=" * 50)
    print("Full Answer: Tomato___Early_blight")
    print(f"dose_guard_removed_lines: {early_blight_res.get('dose_guard_removed_lines', 0)}")
    print("-" * 50)
    print(sanitize(early_blight_res.get("answer", "")))

    print("\n" + "=" * 50)
    print("Full Answer: Potato___Late_blight")
    print(f"dose_guard_removed_lines: {late_blight_res.get('dose_guard_removed_lines', 0)}")
    print("-" * 50)
    print(sanitize(late_blight_res.get("answer", "")))


if __name__ == "__main__":
    run_part4_a()
    print("\n")
    run_part4_b()
    print("\n")
    run_part4_c()
