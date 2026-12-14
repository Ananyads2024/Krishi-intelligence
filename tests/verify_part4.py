"""
KRISHI-INTELLIGENCE -- Part 4 Verification Suite
================================================
Executes:
1. Supplement inspection:
   - Print first 250 characters of each of the 4 tnau_tomato_storage.pdf chunks
   - Print top 8 chunk IDs (with pages) for 'tomato storage temperature humidity'
2. Test cases T13 to T17:
   - T13: rice, 'How to control brown plant hopper in rice?'
   - T14: rice, 'How to manage blast disease in rice?'
   - T15: disease_class 'Tomato___Early_blight'
   - T16: chilli, 'What yield can I expect from chilli?' (must cite page 92)
   - T17: tomato, 'How should ripe tomatoes be stored and at what temperature?'
   - Save full answers to tests/advisory_test2.json (utf-8)
   - Print ASCII summary table
3. Disease coverage matrix for all 17 PlantVillage classes:
   - Print summary table
   - Print full answers for:
     a) Tomato___Tomato_mosaic_virus
     b) Tomato___Early_blight (and blocked_lines_removed)
     c) Tomato___Septoria_leaf_spot
     d) Corn_(maize)___Common_rust_ (and blocked_lines_removed)
4. Cache test:
   - Run T1 twice, print second response's cached value.
5. Overall counts of grounded vs refused answers across all evaluations.
"""
from __future__ import annotations

import sys
import json
import urllib.request
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CHAT_URL = "http://127.0.0.1:8000/api/v1/advisory/chat"
KB_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb" / "chunks.json"
TEST2_OUTPUT_PATH = PROJECT_ROOT / "tests" / "advisory_test2.json"

PLANTVILLAGE_17_CLASSES = [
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


def sanitize_ascii(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return text.encode("ascii", "replace").decode("ascii")


def make_request(url: str, data: dict, timeout: float = 60.0) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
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


def main():
    print("================================================================================")
    print("PART 4: SYSTEM VERIFICATION & COMPREHENSIVE DIAGNOSTICS")
    print("================================================================================")

    # -------------------------------------------------------------------------
    # 1. SUPPLEMENT INSPECTION
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("1. SUPPLEMENT INSPECTION (tnau_tomato_storage.pdf)")
    print("--------------------------------------------------------------------------------")
    with open(KB_CHUNKS_PATH, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    supp_chunks = [c for c in all_chunks if c.get("source") == "tnau_tomato_storage.pdf"]
    print(f"Total chunks from 'tnau_tomato_storage.pdf': {len(supp_chunks)}\n")

    for c in supp_chunks:
        c_id = c["chunk_id"]
        c_pages = c["pages"]
        c_words = c["word_count"]
        preview = sanitize_ascii(c["text"][:250]).replace("\n", " ")
        print(f"[{c_id}] (Pages: {c_pages}, Words: {c_words})")
        print(f"First 250 characters:\n{preview}...\n")

    # Top 8 chunks for 'tomato storage temperature humidity'
    from models.rag.crop_retriever import CropRetriever
    retriever = CropRetriever()
    storage_results = retriever.retrieve("tomato", "tomato storage temperature humidity", k=8)
    print("Top 8 chunks for query 'tomato storage temperature humidity':")
    for rank, res in enumerate(storage_results, 1):
        print(
            f"  Rank {rank}: {res['chunk_id']:<18} | Pages: {res['pages']:<6} | "
            f"Source: {res['source']:<28} | RRF Score: {res['rrf_score']:.5f} | "
            f"Dense: {res['dense_score']:.4f} | BM25: {res['bm25_score']:.2f}"
        )
    print()

    # -------------------------------------------------------------------------
    # 2. RUN TEST CASES T13 TO T17
    # -------------------------------------------------------------------------
    print("--------------------------------------------------------------------------------")
    print("2. RUNNING NEW TEST CASES T13 TO T17")
    print("--------------------------------------------------------------------------------")
    t13_to_t17_cases = [
        {
            "id": "T13",
            "desc": "rice: 'How to control brown plant hopper in rice?'",
            "payload": {
                "crop": "rice",
                "question": "How to control brown plant hopper in rice?",
                "language": "en",
            },
        },
        {
            "id": "T14",
            "desc": "rice: 'How to manage blast disease in rice?'",
            "payload": {
                "crop": "rice",
                "question": "How to manage blast disease in rice?",
                "language": "en",
            },
        },
        {
            "id": "T15",
            "desc": "disease_class='Tomato___Early_blight'",
            "payload": {
                "disease_class": "Tomato___Early_blight",
                "language": "en",
            },
        },
        {
            "id": "T16",
            "desc": "chilli: 'What yield can I expect from chilli?'",
            "payload": {
                "crop": "chilli",
                "question": "What yield can I expect from chilli?",
                "language": "en",
            },
        },
        {
            "id": "T17",
            "desc": "tomato: 'How should ripe tomatoes be stored and at what temperature?'",
            "payload": {
                "crop": "tomato",
                "question": "How should ripe tomatoes be stored and at what temperature?",
                "language": "en",
            },
        },
    ]

    t13_t17_results = []
    for tc in t13_to_t17_cases:
        code, res = make_request(CHAT_URL, tc["payload"])
        t13_t17_results.append({
            "id": tc["id"],
            "desc": tc["desc"],
            "status_code": code,
            "payload": tc["payload"],
            "response": res,
        })

    # Save to tests/advisory_test2.json
    with open(TEST2_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(t13_t17_results, f, ensure_ascii=False, indent=2)
    print(f"Saved full test responses to {TEST2_OUTPUT_PATH}\n")

    # Print ASCII summary table for T13-T17
    header = f"{'ID':<4} | {'Crop':<8} | {'Refused':<8} | {'Reason':<25} | {'Cached':<6} | {'Sources':<7} | {'Model':<28} | {'Status'}"
    print(header)
    print("-" * len(header))
    for item in t13_t17_results:
        t_id = item["id"]
        res = item.get("response", {})
        crop = str(res.get("crop") or "-")
        refused = str(res.get("refused", "-"))
        reason = str(res.get("refusal_reason") or "-")
        if len(reason) > 25:
            reason = reason[:22] + "..."
        cached = str(res.get("cached", "-"))
        sources = len(res.get("sources", []))
        model = str(res.get("model_used") or "-")
        if len(model) > 28:
            model = model[:25] + "..."
        status_str = "OK" if item["status_code"] == 200 else f"ERR {item['status_code']}"
        print(f"{t_id:<4} | {crop:<8} | {refused:<8} | {reason:<25} | {cached:<6} | {sources:<7d} | {model:<28} | {status_str}")
    print("-" * len(header))
    print()

    # Detailed answers for T13-T17
    print("--- Detailed Answers for T13 to T17 ---")
    for item in t13_t17_results:
        t_id = item["id"]
        res = item.get("response", {})
        print(f"\n[{t_id}] {item['desc']}")
        print(f"Crop: {res.get('crop')}, Refused: {res.get('refused')}, Cached: {res.get('cached')}")
        src_summary = ", ".join([f"{s['label']}:{s['source']}(p.{s['pages']})" for s in res.get("sources", [])[:4]])
        print(f"Top Sources: {src_summary}")
        print("Answer text:")
        print(sanitize_ascii(res.get("answer", "")))
        print("-" * 60)

    # -------------------------------------------------------------------------
    # 3. DISEASE COVERAGE MATRIX (17 PLANTVILLAGE CLASSES)
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("3. DISEASE COVERAGE MATRIX (17 PLANTVILLAGE CLASSES)")
    print("--------------------------------------------------------------------------------")
    matrix_results = []
    for cls_name in PLANTVILLAGE_17_CLASSES:
        payload = {"disease_class": cls_name, "language": "en"}
        code, res = make_request(CHAT_URL, payload)
        matrix_results.append({
            "class": cls_name,
            "status_code": code,
            "response": res,
        })

    m_header = f"{'Disease Class':<44} | {'Crop':<8} | {'Refused':<8} | {'Reason':<24} | {'Cached':<6} | {'Blocked Lines':<13} | {'Model'}"
    print(m_header)
    print("-" * len(m_header))
    for m in matrix_results:
        c_name = m["class"]
        res = m.get("response", {})
        crop = str(res.get("crop") or "-")
        refused = str(res.get("refused", "-"))
        reason = str(res.get("refusal_reason") or "-")
        if len(reason) > 24:
            reason = reason[:21] + "..."
        cached = str(res.get("cached", "-"))
        b_lines = res.get("blocked_lines_removed", 0)
        model = str(res.get("model_used") or "-")
        if len(model) > 26:
            model = model[:23] + "..."
        print(f"{c_name:<44} | {crop:<8} | {refused:<8} | {reason:<24} | {cached:<6} | {b_lines:<13d} | {model}")
    print("-" * len(m_header))
    print()

    # Required full answers
    specific_classes = [
        ("a", "Tomato___Tomato_mosaic_virus", False),
        ("b", "Tomato___Early_blight", True),
        ("c", "Tomato___Septoria_leaf_spot", False),
        ("d", "Corn_(maize)___Common_rust_", True),
    ]

    print("--- Specific Full Answers from Disease Coverage Matrix ---")
    for letter, cls_target, show_blocked in specific_classes:
        match = [m for m in matrix_results if m["class"] == cls_target]
        if match:
            res = match[0]["response"]
            print(f"\n({letter}) Disease Class: {cls_target}")
            print(f"Crop: {res.get('crop')}, Refused: {res.get('refused')}, Model: {res.get('model_used')}")
            if show_blocked:
                print(f"Blocked lines removed: {res.get('blocked_lines_removed', 0)}")
            print("Full Answer:")
            print(sanitize_ascii(res.get("answer", "")))
            print("-" * 60)

    # -------------------------------------------------------------------------
    # 4. CACHE TEST (RUN T1 TWICE)
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("4. CACHE VERIFICATION: RUN T1 TWICE")
    print("--------------------------------------------------------------------------------")
    t1_payload = {
        "question": "Which variety, season and seed rate are recommended?",
        "crop": "tomato",
        "language": "en",
    }
    # Run 1
    code1, res1 = make_request(CHAT_URL, t1_payload)
    cached_run1 = res1.get("cached")
    print(f"T1 Run 1: HTTP {code1}, Refused: {res1.get('refused')}, Cached: {cached_run1}")

    # Run 2
    code2, res2 = make_request(CHAT_URL, t1_payload)
    cached_run2 = res2.get("cached")
    print(f"T1 Run 2: HTTP {code2}, Refused: {res2.get('refused')}, Cached: {cached_run2}")
    print(f"Second response cached value: {cached_run2}")
    print()

    # -------------------------------------------------------------------------
    # 5. OVERALL SUMMARY COUNTS
    # -------------------------------------------------------------------------
    print("--------------------------------------------------------------------------------")
    print("5. OVERALL EVALUATION COUNTS")
    print("--------------------------------------------------------------------------------")
    # T13-T17
    t13_17_grounded = sum(1 for m in t13_t17_results if not m.get("response", {}).get("refused"))
    t13_17_refused = sum(1 for m in t13_t17_results if m.get("response", {}).get("refused"))

    # Matrix (17 classes)
    matrix_grounded = sum(1 for m in matrix_results if not m.get("response", {}).get("refused"))
    matrix_refused = sum(1 for m in matrix_results if m.get("response", {}).get("refused"))

    print(f"T13-T17 Tests:  Grounded: {t13_17_grounded} / 5,  Refused: {t13_17_refused} / 5")
    print(f"Disease Matrix: Grounded: {matrix_grounded} / 17, Refused: {matrix_refused} / 17")
    print(f"Total Evaluated in Part 4: Grounded: {t13_17_grounded + matrix_grounded}, Refused: {t13_17_refused + matrix_refused}")
    print("================================================================================")
    print("PART 4 VERIFICATION COMPLETE")
    print("================================================================================")


if __name__ == "__main__":
    main()
