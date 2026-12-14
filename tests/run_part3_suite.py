"""
KRISHI-INTELLIGENCE -- Part 3 Verification Suite
================================================
Executes:
a) 17-class matrix (Tomato___, Potato___, Corn_(maize)___)
   - Columns: class | specific_guidance | refused | blocked_lines_removed | cited pages | first 120 chars
   - For specific_guidance=True: print sentence containing matching alias term (first 150 chars) as evidence
   - Save full results to tests/disease_coverage2.json
b) Print FULL answers for:
   - Tomato___Early_blight
   - Tomato___Late_blight
   - Potato___Early_blight
   - Potato___Late_blight
   - Corn_(maize)___Northern_Leaf_Blight
   (along with blocked_lines_removed)
c) Rice 'How to control brown plant hopper in rice?':
   - Print lines removed by banned-chemical filter (first 100 chars each with active matched)
   - Print final answer
d) Language check:
   - 'What fertilizer dose is recommended for tomato?' with crop=tomato in hi, mr, ta, te, kn, bn
   - Script verification (Unicode ranges)
   - Check numbers appearing in English answer that are missing from translated answer
   - Save full results to tests/lang_check.json (UTF-8)
"""
from __future__ import annotations

import sys
import json
import re
import urllib.request
import urllib.error
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHAT_URL = "http://127.0.0.1:8000/api/v1/advisory/chat"
COVERAGE_OUT_PATH = PROJECT_ROOT / "tests" / "disease_coverage2.json"
LANG_OUT_PATH = PROJECT_ROOT / "tests" / "lang_check.json"
ALIASES_PATH = PROJECT_ROOT / "models" / "rag" / "disease_aliases.json"

with open(ALIASES_PATH, "r", encoding="utf-8") as f:
    DISEASE_ALIASES = json.load(f)

from models.rag.advisory_engine import build_alias_pattern
from models.rag.crop_retriever import CropRetriever

retriever = CropRetriever()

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
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        res_body = e.read().decode("utf-8")
        try:
            return e.code, json.loads(res_body)
        except Exception:
            return e.code, {"error": res_body}


def find_evidence_sentence(crop: str, disease_class: str) -> str:
    terms = DISEASE_ALIASES.get(disease_class, [])
    if not terms:
        return "No alias terms defined."
    patterns = [build_alias_pattern(t) for t in terms]
    dis_name = disease_class.split("___")[1].replace("_", " ")
    query = f"{dis_name} {crop} symptoms management spray control"
    chunks = retriever.retrieve(crop, query, k=8)
    for c in chunks:
        lines = c["text"].splitlines()
        for line in lines:
            line_str = line.strip()
            if any(p.search(line_str) for p in patterns):
                return line_str
    return "No matching sentence found in top-8 chunks."


def main():
    print("================================================================================")
    print("PART 3: DETERMINISTIC DISEASE GUIDANCE & LANGUAGE SUITE")
    print("================================================================================")

    # -------------------------------------------------------------------------
    # PART 3 a: 17-Class Disease Coverage Matrix
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("3 a) 17-CLASS PLANTVILLAGE MATRIX")
    print("--------------------------------------------------------------------------------")

    matrix_results = []
    evidence_dict = {}

    for cls_name in PLANTVILLAGE_17_CLASSES:
        code, res = make_request(CHAT_URL, {"disease_class": cls_name, "language": "en"})
        crop = res.get("crop")
        sg = res.get("specific_guidance")
        ev_sentence = ""
        if sg:
            ev_sentence = find_evidence_sentence(crop, cls_name)
            evidence_dict[cls_name] = ev_sentence

        matrix_results.append({
            "class": cls_name,
            "status_code": code,
            "crop": crop,
            "specific_guidance": sg,
            "refused": res.get("refused"),
            "blocked_lines_removed": res.get("blocked_lines_removed", 0),
            "sources": res.get("sources", []),
            "answer": res.get("answer", ""),
            "evidence": ev_sentence,
            "full_response": res,
        })

    # Save to tests/disease_coverage2.json
    with open(COVERAGE_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(matrix_results, f, ensure_ascii=False, indent=2)

    # Print summary table
    hdr = f"{'Class':<46} | {'Specific':<8} | {'Refused':<7} | {'Blocked':<7} | {'Pages':<10} | {'First 120 chars'}"
    print(hdr)
    print("-" * 140)
    for m in matrix_results:
        c_cls = m["class"]
        c_sg = str(m["specific_guidance"])
        c_ref = str(m["refused"])
        c_blk = str(m["blocked_lines_removed"])
        pages_list = [s.get("pages", "") for s in m["sources"]]
        unique_pages = []
        for p in pages_list:
            if p and p not in unique_pages:
                unique_pages.append(p)
        c_pages = ", ".join(unique_pages) if unique_pages else "-"
        if len(c_pages) > 10:
            c_pages = c_pages[:8] + ".."
        c_text = sanitize_ascii(m["answer"][:120].replace("\n", " "))
        print(f"{c_cls:<46} | {c_sg:<8} | {c_ref:<7} | {c_blk:<7} | {c_pages:<10} | {c_text}")
    print("-" * 140)
    print()

    # Print evidence sentences for specific_guidance=True
    print("Evidence sentences for classes with specific_guidance=True:")
    for cls_name, ev in evidence_dict.items():
        ev_150 = sanitize_ascii(ev[:150])
        print(f"  [{cls_name}]:\n    \"{ev_150}\"")
    print()

    # -------------------------------------------------------------------------
    # PART 3 b: FULL answers for 5 specific classes
    # -------------------------------------------------------------------------
    print("--------------------------------------------------------------------------------")
    print("3 b) FULL ANSWERS FOR 5 SPECIFIC DISEASE CLASSES")
    print("--------------------------------------------------------------------------------")
    targets_b = [
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Corn_(maize)___Northern_Leaf_Blight",
    ]

    for tgt in targets_b:
        match = [m for m in matrix_results if m["class"] == tgt][0]
        res = match["full_response"]
        print(f"\n============================================================")
        print(f"Class: {tgt}")
        print(f"Crop: {match['crop']} | Specific Guidance: {match['specific_guidance']} | Refused: {match['refused']}")
        print(f"Blocked lines removed: {match['blocked_lines_removed']}")
        print("Full Answer Text:")
        print(sanitize_ascii(match["answer"]))
        print("============================================================")

    # -------------------------------------------------------------------------
    # PART 3 c: Rice Brown Planthopper Filter Inspection
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("3 c) RICE: BROWN PLANT HOPPER SAFETY FILTER & ANSWER")
    print("--------------------------------------------------------------------------------")
    rice_payload = {
        "crop": "rice",
        "question": "How to control brown plant hopper in rice?",
        "language": "en",
    }
    r_code, r_res = make_request(CHAT_URL, rice_payload)
    print(f"Query: 'How to control brown plant hopper in rice?' (crop=rice)")
    print(f"Status: {r_code}, Refused: {r_res.get('refused')}, Blocked lines count: {r_res.get('blocked_lines_removed')}\n")

    print("Lines removed by banned-chemical filter:")
    removed_list = r_res.get("removed_lines", [])
    if removed_list:
        for idx, item in enumerate(removed_list, 1):
            line_preview = sanitize_ascii(item["line"][:100])
            active = item["active"]
            print(f"  [{idx}] Active: {active:<16} | Line: {line_preview}")
    else:
        print("  No banned lines detected in retrieved passages.")
    print()

    print("Final Answer:")
    print(sanitize_ascii(r_res.get("answer", "")))
    print("-" * 60)

    # -------------------------------------------------------------------------
    # PART 3 d: Language Check (Tomato fertilizer dose)
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("3 d) MULTI-LANGUAGE FERTILIZER DOSE VERIFICATION")
    print("--------------------------------------------------------------------------------")
    # First get English answer
    q_fert = "What fertilizer dose is recommended for tomato?"
    code_en, res_en = make_request(CHAT_URL, {"crop": "tomato", "question": q_fert, "language": "en"})
    en_answer = res_en.get("answer", "")
    en_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", en_answer))
    print(f"English Reference Answer (numbers found: {sorted(list(en_numbers), key=lambda x: float(x))}):")
    print(sanitize_ascii(en_answer[:200]) + "...\n")

    lang_specs = [
        {"code": "hi", "name": "Hindi", "range": (0x0900, 0x097F), "script_pat": re.compile(r"[\u0900-\u097F]")},
        {"code": "mr", "name": "Marathi", "range": (0x0900, 0x097F), "script_pat": re.compile(r"[\u0900-\u097F]")},
        {"code": "ta", "name": "Tamil", "range": (0x0B80, 0x0BFF), "script_pat": re.compile(r"[\u0B80-\u0BFF]")},
        {"code": "te", "name": "Telugu", "range": (0x0C00, 0x0C7F), "script_pat": re.compile(r"[\u0C00-\u0C7F]")},
        {"code": "kn", "name": "Kannada", "range": (0x0C80, 0x0CFF), "script_pat": re.compile(r"[\u0C80-\u0CFF]")},
        {"code": "bn", "name": "Bengali", "range": (0x0980, 0x09FF), "script_pat": re.compile(r"[\u0980-\u09FF]")},
    ]

    lang_results = {"en": res_en}
    l_hdr = f"{'Lang':<8} | {'Script OK':<10} | {'Blocked':<8} | {'Missing Numbers':<20} | {'Preview'}"
    print(l_hdr)
    print("-" * 90)

    for l_info in lang_specs:
        l_code = l_info["code"]
        l_name = l_info["name"]
        code_l, res_l = make_request(CHAT_URL, {"crop": "tomato", "question": q_fert, "language": l_code})
        lang_results[l_code] = res_l
        ans_text = res_l.get("answer", "")

        has_script = bool(l_info["script_pat"].search(ans_text))
        # Find Latin numbers and Devanagari/Bengali numerals if any
        # Convert vernacular digits to ascii if present
        norm_text = ans_text
        trans_table = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789")
        norm_text = norm_text.translate(trans_table)
        found_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_text))
        missing_nums = en_numbers - found_nums
        missing_str = ", ".join(sorted(list(missing_nums), key=lambda x: float(x))) if missing_nums else "None"
        b_lines = res_l.get("blocked_lines_removed", 0)
        ans_preview = sanitize_ascii(ans_text[:50].replace("\n", " "))
        print(f"{l_name:<8} | {str(has_script):<10} | {b_lines:<8d} | {missing_str:<20} | {ans_preview}...")

    # Save to tests/lang_check.json
    with open(LANG_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(lang_results, f, ensure_ascii=False, indent=2)

    print("-" * 90)
    print(f"\nSaved full language responses to {LANG_OUT_PATH}")

    # -------------------------------------------------------------------------
    # Overall summary counts
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------------")
    print("OVERALL EVALUATION COUNTS")
    print("--------------------------------------------------------------------------------")
    sg_true_cnt = sum(1 for m in matrix_results if m["specific_guidance"] is True)
    sg_false_cnt = sum(1 for m in matrix_results if m["specific_guidance"] is False)
    refused_cnt = sum(1 for m in matrix_results if m["refused"] is True)
    grounded_cnt = sum(1 for m in matrix_results if m["refused"] is False)

    print(f"Matrix (17 Classes):")
    print(f"  specific_guidance=True : {sg_true_cnt}")
    print(f"  specific_guidance=False: {sg_false_cnt}")
    print(f"  Grounded               : {grounded_cnt}")
    print(f"  Refused                : {refused_cnt}")
    print("================================================================================")
    print("PART 3 VERIFICATION COMPLETE")
    print("================================================================================")


if __name__ == "__main__":
    main()
