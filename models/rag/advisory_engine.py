"""
KRISHI-INTELLIGENCE -- Advisory Engine
======================================
Implements crop-routed agricultural advisory using Gemini with strict
knowledge-base grounding, banned chemical safety filtering, storage gating,
hybrid BM25+dense retrieval (k=8), deterministic disease guidance via aliases,
Dose Guard verification, Indic language translation with number conservation,
and SQLite response caching with policy versioning.
"""
from __future__ import annotations

import os
import re
import json
import sqlite3
import hashlib
import logging
from pathlib import Path
from typing import Any, Optional, Dict, List
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load environment
load_dotenv(PROJECT_ROOT / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-lite")

from models.rag.crop_config import CROP_TERMS, CROP_REGEXES
from models.rag.crop_retriever import CropRetriever
from models.rag.dose_guard import apply as apply_dose_guard
from models.rag.translator import translate as translate_text

# Cache DB path
CACHE_DB_PATH = PROJECT_ROOT / "data" / "cache" / "advisory_cache.sqlite"

# Supported crops and languages
SUPPORTED_CROPS = [
    "tomato",
    "chilli",
    "potato",
    "onion",
    "wheat",
    "maize",
    "groundnut",
    "cotton",
    "rice",
]

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "bn": "Bengali",
}

# PlantVillage Disease Class Mapping
DISEASE_PREFIX_MAP = {
    "Tomato": "tomato",
    "Potato": "potato",
    "Corn_(maize)": "maize",
}

DISCLAIMER_TEXT = (
    "Based on the TNAU Crop Production Guides (Tamil Nadu, 2020). "
    "Confirm doses and chemicals with your local agriculture officer."
)

# Load banned actives list
BANNED_ACTIVES_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb" / "banned_actives.json"
if BANNED_ACTIVES_PATH.exists():
    with open(BANNED_ACTIVES_PATH, "r", encoding="utf-8") as f:
        _banned_data = json.load(f)
        BANNED_ACTIVES = _banned_data.get("banned_or_restricted_actives", [])
else:
    BANNED_ACTIVES = [
        "endosulfan",
        "phosphamidon",
        "phorate",
        "monocrotophos",
        "dichlorvos",
        "dicofol",
        "triazophos",
        "trichlorfon",
        "thiometon",
        "methomyl",
        "methyl parathion",
        "methylparathion",
    ]

BANNED_REGEXES = [
    re.compile(r"\b" + re.escape(act) + r"\b", re.IGNORECASE)
    for act in BANNED_ACTIVES
]

# Load disease aliases
DISEASE_ALIASES_PATH = PROJECT_ROOT / "models" / "rag" / "disease_aliases.json"
if DISEASE_ALIASES_PATH.exists():
    with open(DISEASE_ALIASES_PATH, "r", encoding="utf-8") as f:
        DISEASE_ALIASES: dict[str, list[str]] = json.load(f)
else:
    DISEASE_ALIASES = {}


def build_alias_pattern(term: str) -> re.Pattern:
    """Build case-insensitive, whole-word, plural-safe regex for an alias term."""
    words = term.strip().split()
    if len(words) == 1:
        w = words[0]
        if w.endswith("s"):
            pattern_str = rf"\b{re.escape(w)}(?:es)?\b"
        else:
            pattern_str = rf"\b{re.escape(w)}(?:s|es)?\b"
    else:
        first_part = r"\s+".join(re.escape(w) for w in words[:-1])
        last_word = words[-1]
        if last_word.endswith("s"):
            last_part = rf"{re.escape(last_word)}(?:es)?"
        else:
            last_part = rf"{re.escape(last_word)}(?:s|es)?"
        pattern_str = rf"\b{first_part}\s+{last_part}\b"
    return re.compile(pattern_str, re.IGNORECASE)


# Precompiled alias patterns
DISEASE_ALIAS_PATTERNS: dict[str, list[re.Pattern]] = {
    cls_name: [build_alias_pattern(t) for t in terms]
    for cls_name, terms in DISEASE_ALIASES.items()
}

# System instruction template strings for policy versioning
SYSTEM_INSTRUCTION_BASE = (
    "You are an agricultural assistant for farmers in Tamil Nadu, India. "
    "Answer ONLY from the numbered passages. "
    "Never use outside knowledge. Never recommend a chemical that is not named in the passages. "
    "Never recommend any of these banned or restricted chemicals: {banned_list}. "
    "Use at most 150 words, plain language and short bullet lines, give doses exactly as written with units, "
    "and cite passages like [P2]. "
    "Write the answer in English. Keep chemical names, doses and units exactly as written."
)

SYSTEM_INSTRUCTION_DISEASE_PEST_EXTRA = (
    "Prefer biological and cultural options named in the passages. List at most 3 chemical options in total."
)

SYSTEM_INSTRUCTION_DISEASE_GUIDED = (
    "The passages DO contain guidance for {disease}. Lead with exactly that guidance, with doses and timings as written. "
    "Do not say the guide lacks guidance. Mention other diseases only if needed (maximum 2 short lines)."
)

SYSTEM_INSTRUCTION_NON_DISEASE = (
    "Answer only from the passages; if they do not contain the answer, reply exactly NOT_IN_KB."
)

# Singleton retriever and gemini client
_retriever_instance: Optional[CropRetriever] = None
_gemini_client: Any = None
_kb_version_cache: Optional[str] = None
_policy_version_cache: Optional[str] = None


def get_retriever() -> CropRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        kb_dir = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb"
        _retriever_instance = CropRetriever(kb_dir=kb_dir)
    return _retriever_instance


def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env file.")
        from google import genai
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def is_gemini_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def get_kb_version() -> str:
    global _kb_version_cache
    if _kb_version_cache is None:
        chunks_path = PROJECT_ROOT / "data" / "processed" / "rag" / "crop_kb" / "chunks.json"
        if chunks_path.exists():
            _kb_version_cache = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
        else:
            _kb_version_cache = "unknown"
    return _kb_version_cache


def get_policy_version() -> str:
    global _policy_version_cache
    if _policy_version_cache is None:
        h = hashlib.sha256()
        # 1. System instruction strings
        instruction_text = (
            SYSTEM_INSTRUCTION_BASE + "\n" +
            SYSTEM_INSTRUCTION_DISEASE_PEST_EXTRA + "\n" +
            SYSTEM_INSTRUCTION_DISEASE_GUIDED + "\n" +
            SYSTEM_INSTRUCTION_NON_DISEASE
        )
        h.update(instruction_text.encode("utf-8"))

        # 2. banned_actives.json contents
        if BANNED_ACTIVES_PATH.exists():
            h.update(BANNED_ACTIVES_PATH.read_bytes())

        # 3. disease_aliases.json contents
        if DISEASE_ALIASES_PATH.exists():
            h.update(DISEASE_ALIASES_PATH.read_bytes())

        # 4. dose_guard.py contents
        dose_guard_file = PROJECT_ROOT / "models" / "rag" / "dose_guard.py"
        if dose_guard_file.exists():
            h.update(dose_guard_file.read_bytes())

        # 5. translator.py contents
        translator_file = PROJECT_ROOT / "models" / "rag" / "translator.py"
        if translator_file.exists():
            h.update(translator_file.read_bytes())

        _policy_version_cache = h.hexdigest()
    return _policy_version_cache


def init_cache_db():
    CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(CACHE_DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS advisory_cache (
                cache_key TEXT PRIMARY KEY,
                crop TEXT,
                topic TEXT,
                question TEXT,
                disease_class TEXT,
                language TEXT,
                model TEXT,
                kb_version TEXT,
                policy_version TEXT,
                response_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def compute_cache_key(
    crop: str,
    topic: str,
    question: str,
    disease_class: Optional[str],
    language: str,
    model: str,
    kb_version: str,
    policy_version: str,
) -> str:
    raw_str = (
        f"{crop}:{topic}:{question.strip().lower()}:"
        f"{disease_class or ''}:{language}:{model}:{kb_version}:{policy_version}"
    )
    return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()


def get_cached_response(cache_key: str) -> Optional[dict]:
    try:
        init_cache_db()
        with sqlite3.connect(str(CACHE_DB_PATH)) as conn:
            cur = conn.cursor()
            cur.execute("SELECT response_json FROM advisory_cache WHERE cache_key = ?", (cache_key,))
            row = cur.fetchone()
            if row:
                res = json.loads(row[0])
                res["cached"] = True
                return res
    except Exception as e:
        logger.warning(f"Cache read error: {e}")
    return None


def store_cached_response(
    cache_key: str,
    crop: str,
    topic: str,
    question: str,
    disease_class: Optional[str],
    language: str,
    model: str,
    kb_version: str,
    policy_version: str,
    response: dict,
):
    if response.get("refused"):
        return
    try:
        init_cache_db()
        save_dict = dict(response)
        save_dict["cached"] = False
        with sqlite3.connect(str(CACHE_DB_PATH)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO advisory_cache 
                (cache_key, crop, topic, question, disease_class, language, model, kb_version, policy_version, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    crop,
                    topic,
                    question.strip().lower(),
                    disease_class or "",
                    language,
                    model,
                    kb_version,
                    policy_version,
                    json.dumps(save_dict, ensure_ascii=False),
                ),
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"Cache write error: {e}")


def detect_crop(question: Optional[str]) -> Optional[str]:
    """
    Detect crop from question using CROP_TERMS whole-word matches including plurals.
    Returns the crop ONLY if exactly one crop matches, else None.
    """
    if not question:
        return None
    matches = []
    for crop in SUPPORTED_CROPS:
        if crop in CROP_REGEXES and CROP_REGEXES[crop].search(question):
            matches.append(crop)
    if len(matches) == 1:
        return matches[0]
    return None


def detect_topic(question: Optional[str]) -> str:
    """
    Detect topic from keyword lists:
    seed: variety, seed, sow, season
    fertilizer: fertilizer, manure, npk, dose, nutrient
    storage: store, storage, spoil, shelf life
    disease: disease, pest, spray, blight, rot, wilt, insect
    Returns 'seed', 'fertilizer', 'storage', 'disease', or 'general'.
    """
    if not question:
        return "general"
    q_lower = question.lower()

    topic_keywords = {
        "storage": [r"\bstor(e|ed|age)\b", r"\bspoil\w*\b", r"\bshelf[- ]life\b", r"\bcold storage\b"],
        "seed": [r"\bvariet(y|ies)\b", r"\bseed(s|ing)?\b", r"\bsow(ing|n)?\b", r"\bseason(s)?\b"],
        "fertilizer": [r"\bfertili[zs]er(s)?\b", r"\bmanure(s)?\b", r"\bnpk\b", r"\bdose(s)?\b", r"\bnutrient(s)?\b"],
        "disease": [r"\bdisease(s)?\b", r"\bpest(s)?\b", r"\bspray(ing)?\b", r"\bblight\b", r"\brot(ting)?\b", r"\bwilt\b", r"\binsect(s)?\b"],
    }

    scores = {}
    for topic, patterns in topic_keywords.items():
        score = sum(1 for p in patterns if re.search(p, q_lower))
        scores[topic] = score

    best_topic = max(scores, key=scores.get)
    if scores[best_topic] > 0:
        return best_topic
    return "general"


def parse_disease_class(disease_class: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parses PlantVillage class name 'Crop___Disease'.
    Returns (mapped_crop, disease_name).
    """
    if not disease_class or "___" not in disease_class:
        return None, None

    prefix, suffix = disease_class.split("___", 1)
    mapped_crop = DISEASE_PREFIX_MAP.get(prefix, None)
    disease_name = suffix.replace("_", " ").strip()
    return mapped_crop, disease_name


def call_gemini(system_instruction: str, user_prompt: str) -> tuple[str, str]:
    """
    Calls Gemini using google-genai package with temperature 0.2.
    Uses GEMINI_MODEL from .env as primary; defaults to 'models/gemini-3.1-flash-lite'.
    If a call returns a 404 NOT_FOUND error, does NOT retry; raises a clear error naming the model.
    Retries transient server errors (e.g. 503 ServerError) with short backoff.
    Returns (response_text, model_used).
    """
    import time
    client = get_gemini_client()
    from google.genai import types

    primary_model = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-lite")

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.2,
    )

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=primary_model,
                contents=user_prompt,
                config=config,
            )
            return (response.text.strip(), primary_model)
        except Exception as err:
            err_msg = str(err)
            if "404" in err_msg or "NOT_FOUND" in err_msg or "not found" in err_msg.lower():
                raise RuntimeError(f"Gemini model '{primary_model}' returned 404 NOT_FOUND: {err}") from err
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise err


def answer(
    question: Optional[str] = None,
    crop: Optional[str] = None,
    disease_class: Optional[str] = None,
    language: str = "en",
) -> dict:
    """
    Performs grounded advisory pipeline:
    1. Resolve crop. Refuse if unsupported/none.
    2. If disease_class given and healthy: return healthy message.
    3. Retrieve k=8 with hybrid CropRetriever (BM25 + Dense RRF).
       Query for disease_class: f"{dis_name} {resolved_crop} symptoms management spray control".
    4. Safety line removal: remove lines containing banned actives, track removed lines.
    5. Disease deterministic guidance check:
       - If alias term occurs in retained passages -> specific_guidance = True.
         Move matching passages to front (P1...), lead with disease guidance in Gemini.
       - If no alias term occurs -> specific_guidance = False.
         Do NOT call Gemini. Return standard refusal with no sources.
       - For free-text questions: specific_guidance = None.
    6. Storage gate.
    7. English-first generation via Gemini.
    8. Dose Guard verification on English answer.
    9. Translation via translator.translate for non-English.
    10. Cache both English and final response in SQLite with policy versioning.
    """
    # Validate language
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language '{language}'. Supported: {sorted(list(LANGUAGES.keys()))}")
    lang_name = LANGUAGES[language]

    # Step 1: Resolve the crop
    resolved_crop = None
    if crop:
        c_clean = crop.strip().lower()
        if c_clean in SUPPORTED_CROPS:
            resolved_crop = c_clean

    dis_crop = None
    dis_name = None
    if not resolved_crop and disease_class:
        dis_crop, dis_name = parse_disease_class(disease_class)
        if dis_crop in SUPPORTED_CROPS:
            resolved_crop = dis_crop

    if not resolved_crop and question:
        detected = detect_crop(question)
        if detected in SUPPORTED_CROPS:
            resolved_crop = detected

    if not resolved_crop:
        return {
            "answer": (
                "Crop not specified or unsupported. Supported crops are: "
                + ", ".join(SUPPORTED_CROPS)
                + "."
            ),
            "language": language,
            "crop": None,
            "topic": detect_topic(question) if question else "general",
            "refused": True,
            "refusal_reason": "crop_not_specified_or_unsupported",
            "sources": [],
            "blocked_lines_removed": 0,
            "model_used": None,
            "disclaimer": DISCLAIMER_TEXT,
            "cached": False,
            "specific_guidance": None,
            "removed_lines": [],
            "translation_verified": True,
            "translation_method": None,
            "dose_guard_removed_lines": 0,
        }

    # Step 2: Handle disease_class healthy early-exit
    active_question = question.strip() if question else ""
    if disease_class:
        if not dis_name:
            _, dis_name = parse_disease_class(disease_class)

        if dis_name and dis_name.lower() == "healthy":
            healthy_en = (
                f"No disease detected for {resolved_crop}. "
                "The plant appears healthy; continue standard agronomic practices and regular monitoring."
            )
            if language == "en":
                final_answer = healthy_en
                tr_verified = True
                tr_method = None
            else:
                tr_res = translate_text(healthy_en, language)
                if tr_res["verified"]:
                    final_answer = tr_res["text"]
                else:
                    final_answer = f"{healthy_en}\n\nTranslation could not be verified, so this answer is shown in English."
                tr_verified = tr_res["verified"]
                tr_method = tr_res["method"]

            return {
                "answer": final_answer,
                "language": language,
                "crop": resolved_crop,
                "topic": "disease",
                "refused": False,
                "refusal_reason": None,
                "sources": [],
                "blocked_lines_removed": 0,
                "model_used": None,
                "disclaimer": DISCLAIMER_TEXT,
                "cached": False,
                "specific_guidance": False,
                "removed_lines": [],
                "translation_verified": tr_verified,
                "translation_method": tr_method,
                "dose_guard_removed_lines": 0,
            }

        if not active_question:
            active_question = f"How to manage {dis_name} in {resolved_crop}?"

    topic = "disease" if disease_class else detect_topic(active_question)
    q_clean = question.strip().lower() if question else ""
    model_name = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-lite")
    kb_ver = get_kb_version()
    policy_ver = get_policy_version()

    cache_key_lang = compute_cache_key(
        crop=resolved_crop,
        topic=topic,
        question=q_clean,
        disease_class=disease_class,
        language=language,
        model=model_name,
        kb_version=kb_ver,
        policy_version=policy_ver,
    )
    cache_key_en = compute_cache_key(
        crop=resolved_crop,
        topic=topic,
        question=q_clean,
        disease_class=disease_class,
        language="en",
        model=model_name,
        kb_version=kb_ver,
        policy_version=policy_ver,
    )

    # Step 3: Check cache hit for requested language first
    cached_hit = get_cached_response(cache_key_lang)
    if cached_hit is not None:
        cached_hit["cached"] = True
        return cached_hit

    # If language != "en", check if English response is cached
    cached_en = None
    if language != "en":
        cached_en = get_cached_response(cache_key_en)
        if cached_en is not None and not cached_en.get("refused"):
            en_text = cached_en.get("answer", "")
            tr_res = translate_text(en_text, language)
            if tr_res["verified"]:
                final_text = tr_res["text"]
            else:
                final_text = f"{en_text}\n\nTranslation could not be verified, so this answer is shown in English."

            res_payload = dict(cached_en)
            res_payload["answer"] = final_text
            res_payload["language"] = language
            res_payload["translation_verified"] = tr_res["verified"]
            res_payload["translation_method"] = tr_res["method"]
            res_payload["translation_retries"] = tr_res.get("retries", 0)
            res_payload["translation_missing_numbers"] = tr_res.get("missing_numbers", [])
            res_payload["translation_native_digits"] = tr_res.get("native_digits_count", 0)
            res_payload["translation_script_ok"] = tr_res.get("script_ok", True)
            res_payload["cached"] = False

            store_cached_response(
                cache_key=cache_key_lang,
                crop=resolved_crop,
                topic=topic,
                question=q_clean,
                disease_class=disease_class,
                language=language,
                model=res_payload.get("model_used") or model_name,
                kb_version=kb_ver,
                policy_version=policy_ver,
                response=res_payload,
            )
            return res_payload

    # Step 4: Hybrid retrieval k=8
    if disease_class:
        retrieval_query = f"{dis_name} {resolved_crop} symptoms management spray control"
    else:
        retrieval_query = active_question

    retriever = get_retriever()
    retrieved_chunks = retriever.retrieve(resolved_crop, retrieval_query, k=8)

    # Step 5: Safety line removal
    blocked_lines_removed = 0
    safe_passages = []
    removed_lines_info = []

    for idx, chunk in enumerate(retrieved_chunks):
        lines = chunk["text"].splitlines()
        clean_lines = []
        for line in lines:
            matched_act = None
            for pat, act in zip(BANNED_REGEXES, BANNED_ACTIVES):
                if pat.search(line):
                    matched_act = act
                    break
            if matched_act:
                blocked_lines_removed += 1
                removed_lines_info.append({"line": line, "active": matched_act})
            else:
                clean_lines.append(line)
        cleaned_text = "\n".join(clean_lines).strip()
        safe_passages.append({
            "source": chunk["source"],
            "pages": chunk["pages"],
            "score": chunk["score"],
            "text": cleaned_text,
        })

    # Step 6: Deterministic disease guidance check for disease_class requests
    specific_guidance: Optional[bool] = None

    if disease_class:
        alias_pats = DISEASE_ALIAS_PATTERNS.get(disease_class, [])
        matching_passages = []
        non_matching_passages = []

        for p in safe_passages:
            has_term = any(pat.search(p["text"]) for pat in alias_pats)
            if has_term:
                matching_passages.append(p)
            else:
                non_matching_passages.append(p)

        if matching_passages:
            specific_guidance = True
            # Move passages containing alias term to the front (P1...)
            safe_passages = matching_passages + non_matching_passages
        else:
            specific_guidance = False

    # If specific_guidance is False: do NOT call Gemini for knowledge, return deterministic response
    if disease_class and not specific_guidance:
        eng_fallback = (
            f"The Tamil Nadu crop guide has no specific guidance for {dis_name} in {resolved_crop}. "
            f"Please consult your local agriculture officer or Krishi Vigyan Kendra."
        )
        if language == "en":
            fallback_answer = eng_fallback
            tr_verified = True
            tr_method = "gemini"
        else:
            tr_res = translate_text(eng_fallback, language)
            if tr_res["verified"]:
                fallback_answer = tr_res["text"]
            else:
                fallback_answer = f"{eng_fallback}\n\nTranslation could not be verified, so this answer is shown in English."
            tr_verified = tr_res["verified"]
            tr_method = tr_res["method"]

        res_payload = {
            "answer": fallback_answer,
            "language": language,
            "crop": resolved_crop,
            "topic": topic,
            "refused": False,
            "refusal_reason": None,
            "sources": [],
            "blocked_lines_removed": blocked_lines_removed,
            "model_used": model_name,
            "disclaimer": DISCLAIMER_TEXT,
            "cached": False,
            "specific_guidance": False,
            "removed_lines": removed_lines_info,
            "translation_verified": tr_verified,
            "translation_method": tr_method,
            "dose_guard_removed_lines": 0,
            "translation_retries": tr_res.get("retries", 0) if language != "en" else 0,
            "translation_missing_numbers": tr_res.get("missing_numbers", []) if language != "en" else [],
            "translation_native_digits": tr_res.get("native_digits_count", 0) if language != "en" else 0,
            "translation_script_ok": tr_res.get("script_ok", True) if language != "en" else True,
        }
        store_cached_response(
            cache_key=cache_key_lang,
            crop=resolved_crop,
            topic=topic,
            question=q_clean,
            disease_class=disease_class,
            language=language,
            model=model_name,
            kb_version=kb_ver,
            policy_version=policy_ver,
            response=res_payload,
        )
        return res_payload

    # Prepare sources
    sources = [
        {
            "label": f"P{i+1}",
            "source": p["source"],
            "pages": p["pages"],
            "score": round(float(p["score"]), 4),
        }
        for i, p in enumerate(safe_passages)
    ]

    # Step 7: Storage gate
    if topic == "storage":
        has_storage_info = False
        if resolved_crop != "potato":
            has_storage_info = any(
                re.search(r"\b(stor(e|ed|age)|cold stor\w*|warehouse(s)?|godown(s)?)\b", p["text"], re.IGNORECASE)
                for p in safe_passages if p["text"]
            )
        if not has_storage_info:
            return {
                "answer": f"The knowledge base has no verified storage guidance for {resolved_crop}.",
                "language": language,
                "crop": resolved_crop,
                "topic": topic,
                "refused": True,
                "refusal_reason": "no_storage_information",
                "sources": sources,
                "blocked_lines_removed": blocked_lines_removed,
                "model_used": None,
                "disclaimer": DISCLAIMER_TEXT,
                "cached": False,
                "specific_guidance": specific_guidance,
                "removed_lines": removed_lines_info,
                "translation_verified": True,
                "translation_method": None,
                "dose_guard_removed_lines": 0,
            }

    # Step 8: Build system instruction (always English) and user prompt
    banned_list_str = ", ".join(BANNED_ACTIVES)
    base_instruction = SYSTEM_INSTRUCTION_BASE.format(banned_list=banned_list_str)

    extra_parts = []
    is_disease_pest = (
        (topic == "disease")
        or bool(disease_class)
        or bool(re.search(r"\b(disease|pest|insect|blight|rot|wilt|hopper|borer|caterpillar)\b", active_question, re.IGNORECASE))
    )
    if is_disease_pest:
        extra_parts.append(SYSTEM_INSTRUCTION_DISEASE_PEST_EXTRA)

    if disease_class and specific_guidance:
        extra_parts.append(SYSTEM_INSTRUCTION_DISEASE_GUIDED.format(disease=dis_name))
    else:
        extra_parts.append(SYSTEM_INSTRUCTION_NON_DISEASE)

    system_instruction = f"{base_instruction} {' '.join(extra_parts)}"

    passages_text_blocks = []
    for idx, p in enumerate(safe_passages):
        label = f"P{idx+1}"
        passages_text_blocks.append(f"[{label}] (Pages: {p['pages']})\n{p['text']}")

    user_content = (
        "Passages:\n"
        + "\n\n".join(passages_text_blocks)
        + f"\n\nQuestion: {active_question}"
    )

    try:
        gemini_reply, model_used = call_gemini(system_instruction, user_content)
    except Exception as gemini_err:
        # Fallback to cache if available
        cached_fallback = get_cached_response(cache_key_lang) or get_cached_response(cache_key_en)
        if cached_fallback is not None:
            cached_fallback["cached"] = True
            return cached_fallback
        raise gemini_err

    # Step 9: Check NOT_IN_KB
    if "NOT_IN_KB" in gemini_reply:
        return {
            "answer": "The knowledge base does not contain sufficient verified information to answer this question.",
            "language": language,
            "crop": resolved_crop,
            "topic": topic,
            "refused": True,
            "refusal_reason": "not_in_knowledge_base",
            "sources": sources,
            "blocked_lines_removed": blocked_lines_removed,
            "model_used": model_used,
            "disclaimer": DISCLAIMER_TEXT,
            "cached": False,
            "specific_guidance": specific_guidance,
            "removed_lines": removed_lines_info,
            "translation_verified": True,
            "translation_method": None,
            "dose_guard_removed_lines": 0,
        }

    # Step 10: Output scan for banned chemicals
    for pat in BANNED_REGEXES:
        if pat.search(gemini_reply):
            return {
                "answer": "The generated advisory contained a restricted or banned chemical and was blocked.",
                "language": language,
                "crop": resolved_crop,
                "topic": topic,
                "refused": True,
                "refusal_reason": "blocked_banned_chemical",
                "sources": sources,
                "blocked_lines_removed": blocked_lines_removed,
                "model_used": model_used,
                "disclaimer": DISCLAIMER_TEXT,
                "cached": False,
                "specific_guidance": specific_guidance,
                "removed_lines": removed_lines_info,
                "translation_verified": True,
                "translation_method": None,
                "dose_guard_removed_lines": 0,
            }

    # Step 11: Dose Guard verification on English answer
    passage_raw_texts = [p["text"] for p in safe_passages]
    dose_res = apply_dose_guard(gemini_reply, passage_raw_texts)
    dose_guard_removed_count = len(dose_res.removed_lines)

    if dose_res.refused:
        return {
            "answer": dose_res.cleaned_text,
            "language": language,
            "crop": resolved_crop,
            "topic": topic,
            "refused": True,
            "refusal_reason": "dose_not_verified",
            "sources": sources,
            "blocked_lines_removed": blocked_lines_removed,
            "model_used": model_used,
            "disclaimer": DISCLAIMER_TEXT,
            "cached": False,
            "specific_guidance": specific_guidance,
            "removed_lines": removed_lines_info,
            "translation_verified": True,
            "translation_method": None,
            "dose_guard_removed_lines": dose_guard_removed_count,
        }

    english_cleaned_answer = dose_res.cleaned_text

    # Cache English answer separately
    en_payload = {
        "answer": english_cleaned_answer,
        "language": "en",
        "crop": resolved_crop,
        "topic": topic,
        "refused": False,
        "refusal_reason": None,
        "sources": sources,
        "blocked_lines_removed": blocked_lines_removed,
        "model_used": model_used,
        "disclaimer": DISCLAIMER_TEXT,
        "cached": False,
        "specific_guidance": specific_guidance,
        "removed_lines": removed_lines_info,
        "translation_verified": True,
        "translation_method": "gemini",
        "dose_guard_removed_lines": dose_guard_removed_count,
    }
    store_cached_response(
        cache_key=cache_key_en,
        crop=resolved_crop,
        topic=topic,
        question=q_clean,
        disease_class=disease_class,
        language="en",
        model=model_used,
        kb_version=kb_ver,
        policy_version=policy_ver,
        response=en_payload,
    )

    if language == "en":
        return en_payload

    # Step 12: Translation for other languages
    tr_res = translate_text(english_cleaned_answer, language)
    if tr_res["verified"]:
        final_answer = tr_res["text"]
    else:
        final_answer = f"{english_cleaned_answer}\n\nTranslation could not be verified, so this answer is shown in English."

    final_payload = {
        "answer": final_answer,
        "language": language,
        "crop": resolved_crop,
        "topic": topic,
        "refused": False,
        "refusal_reason": None,
        "sources": sources,
        "blocked_lines_removed": blocked_lines_removed,
        "model_used": model_used,
        "disclaimer": DISCLAIMER_TEXT,
        "cached": False,
        "specific_guidance": specific_guidance,
        "removed_lines": removed_lines_info,
        "translation_verified": tr_res["verified"],
        "translation_method": tr_res["method"],
        "dose_guard_removed_lines": dose_guard_removed_count,
        "translation_retries": tr_res.get("retries", 0),
        "translation_missing_numbers": tr_res.get("missing_numbers", []),
        "translation_native_digits": tr_res.get("native_digits_count", 0),
        "translation_script_ok": tr_res.get("script_ok", True),
    }

    store_cached_response(
        cache_key=cache_key_lang,
        crop=resolved_crop,
        topic=topic,
        question=q_clean,
        disease_class=disease_class,
        language=language,
        model=model_used,
        kb_version=kb_ver,
        policy_version=policy_ver,
        response=final_payload,
    )

    return final_payload
