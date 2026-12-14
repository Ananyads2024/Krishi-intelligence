"""
KRISHI-INTELLIGENCE -- Translation Module
=========================================
Handles faithful agricultural translation with strict number and script verification.
Verifies number conservation and script ratio against hallucinations or dropped doses.
"""
from __future__ import annotations

import os
import re
import collections
from pathlib import Path
from typing import Any, Optional, Dict, List

# Target script Unicode ranges (inclusive)
SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),  # Devanagari
    "bn": (0x0980, 0x09FF),  # Bengali
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "kn": (0x0C80, 0x0CFF),  # Kannada
}

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
}

# Native script digits to ASCII '0'-'9' mapping
NATIVE_DIGIT_MAP: dict[str, str] = {}
for base in [0x0966, 0x09E6, 0x0BE6, 0x0C66, 0x0CE6]:
    for digit in range(10):
        NATIVE_DIGIT_MAP[chr(base + digit)] = str(digit)


def map_native_digits_to_ascii(text: str) -> str:
    """Map native Indic script digits to standard ASCII digits '0'-'9'."""
    if not text:
        return ""
    return "".join(NATIVE_DIGIT_MAP.get(ch, ch) for ch in text)


def count_native_digits(text: str) -> int:
    """Count how many native Indic script digits appear in the text."""
    if not text:
        return 0
    return sum(1 for ch in text if ch in NATIVE_DIGIT_MAP)


def normalize_num_token(s: str) -> str:
    """Normalize a numeric string token for robust equality comparison."""
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except Exception:
        return s


def extract_numbers(text: str) -> list[str]:
    """Extract and normalize all numbers (integers and decimals) from text."""
    raw_nums = re.findall(r"\d+(?:\.\d+)?", text)
    return [normalize_num_token(n) for n in raw_nums]


def verify_translation(
    english_text: str,
    translated_text: str,
    lang: str,
) -> tuple[bool, bool, list[str], int]:
    """
    Verify translation:
    1. Check if at least 30% of alphabetic letters belong to the target script.
    2. Count native digits before mapping.
    3. Map native digits to ASCII 0-9.
    4. Verify that every number in english_text appears at least as many times in translated_text (Counter).
    Returns (verified, script_ok, missing_numbers, native_digits_count).
    """
    native_digits_count = count_native_digits(translated_text)
    norm_tr = map_native_digits_to_ascii(translated_text)

    # 1. Script check
    script_ok = True
    if lang in SCRIPT_RANGES:
        min_cp, max_cp = SCRIPT_RANGES[lang]
        letters = [c for c in translated_text if c.isalpha()]
        if letters:
            target_letters = [c for c in letters if min_cp <= ord(c) <= max_cp]
            ratio = len(target_letters) / len(letters)
            script_ok = ratio >= 0.30
        else:
            script_ok = False

    # 2. Number conservation check
    en_nums = extract_numbers(english_text)
    tr_nums = extract_numbers(norm_tr)

    en_counter = collections.Counter(en_nums)
    tr_counter = collections.Counter(tr_nums)

    missing_numbers = []
    for num, count in en_counter.items():
        if tr_counter[num] < count:
            missing_numbers.extend([num] * (count - tr_counter[num]))

    verified = script_ok and (len(missing_numbers) == 0)
    return verified, script_ok, missing_numbers, native_digits_count


def _call_gemini_translate(prompt: str, user_content: str) -> str:
    """Helper to invoke Gemini API with the primary model for translation."""
    import time
    from dotenv import load_dotenv
    project_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(project_root / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not configured for translation.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-lite")

    config = types.GenerateContentConfig(
        system_instruction=prompt,
        temperature=0.1,
    )

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_content,
                config=config,
            )
            return resp.text.strip()
        except Exception as err:
            err_msg = str(err)
            if "404" in err_msg or "NOT_FOUND" in err_msg or "not found" in err_msg.lower():
                raise RuntimeError(f"Gemini translation model '{model}' returned 404 NOT_FOUND: {err}") from err
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise err


def translate(text: str, lang: str) -> dict[str, Any]:
    """
    Replace this function body with IndicTrans2 later; keep the same interface.

    Translates English text into the target language using Gemini with strict
    fidelity checks (native digit mapping, number conservation, target script ratio).
    """
    if not text or lang == "en":
        return {
            "text": text,
            "method": "gemini",
            "verified": True,
            "retries": 0,
            "missing_numbers": [],
            "native_digits_count": 0,
            "script_ok": True,
        }

    lang_name = LANGUAGE_NAMES.get(lang, lang)
    base_system_prompt = (
        f"Translate faithfully into {lang_name}. Do not change, omit or add any number, "
        f"unit, chemical name or citation marker like [P1]. Keep every digit as ASCII 0-9 "
        f"and keep chemical names in Latin script. Keep line breaks and bullets."
    )

    retries = 0
    raw_translation = _call_gemini_translate(base_system_prompt, text)
    verified, script_ok, missing_numbers, native_digits_count = verify_translation(
        text, raw_translation, lang
    )

    if not verified:
        retries = 1
        missing_desc = ", ".join(missing_numbers) if missing_numbers else "none"
        retry_prompt = (
            f"{base_system_prompt}\n"
            f"The previous translation was missing the following numbers: {missing_desc}. "
            f"Ensure all numbers, units, chemical names and citation markers like [P1] from the original text are retained exactly."
        )
        try:
            retry_translation = _call_gemini_translate(retry_prompt, text)
            v2, s2, m2, nd2 = verify_translation(text, retry_translation, lang)
            if v2:
                norm_v2 = map_native_digits_to_ascii(retry_translation)
                return {
                    "text": norm_v2,
                    "method": "gemini",
                    "verified": True,
                    "retries": retries,
                    "missing_numbers": [],
                    "native_digits_count": nd2,
                    "script_ok": s2,
                }
            else:
                missing_numbers = m2
                script_ok = s2
                native_digits_count = nd2
        except Exception:
            pass

        # If it still fails, return the English text with verified=false
        return {
            "text": text,
            "method": "gemini",
            "verified": False,
            "retries": retries,
            "missing_numbers": missing_numbers,
            "native_digits_count": native_digits_count,
            "script_ok": script_ok,
        }

    norm_translation = map_native_digits_to_ascii(raw_translation)
    return {
        "text": norm_translation,
        "method": "gemini",
        "verified": True,
        "retries": retries,
        "missing_numbers": [],
        "native_digits_count": native_digits_count,
        "script_ok": script_ok,
    }
