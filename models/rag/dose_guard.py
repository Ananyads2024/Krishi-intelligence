"""
KRISHI-INTELLIGENCE -- Dose Guard Module
========================================
Extracts and verifies chemical/fertilizer dosages against retrieved ICAR passages.
Prevents hallucinated dosage rates from reaching the farmer.
"""
from __future__ import annotations

import re
from typing import Optional, List, Tuple


DOSE_REGEX = re.compile(
    r"\b(\d+(?:\.\d+)?(?:\s*(?:[-–—]|to)\s*\d+(?:\.\d+)?)?)\s*"
    r"(litres|liters|litre|liter|lit|kg|mg|ml|cc|ppm|g|t|q|l|%)(?:\s*/\s*[a-zA-Z0-9.\-]+)?"
    r"(?![a-zA-Z0-9])",
    re.IGNORECASE,
)


def normalise_dose_string(raw_span: str) -> str:
    """
    Normalise raw dose string:
    - drop part after any '/' (e.g. '1000 ml/ha' -> '1000 ml')
    - replace dashes/to with '-'
    - remove spaces
    - lowercase
    """
    span = raw_span
    if "/" in span:
        span = span.split("/", 1)[0]
    span = re.sub(r"[-–—]|(?<=\d)\s*to\s*(?=\d)", "-", span, flags=re.IGNORECASE)
    span = re.sub(r"\s+", "", span)
    return span.lower()


def extract_doses(text: str) -> list[str]:
    """
    Find every dose with regex: number (optionally a range using -, en-dash, or 'to')
    followed by optional spaces and unit token from:
    kg, g, mg, ml, l, lit, litre, litres, liter, liters, t, q, cc, ppm, %.
    Normalise each to a string without spaces, all dashes as '-', lower case,
    and with the part after any '/' dropped.
    """
    if not text:
        return []
    doses = []
    for m in DOSE_REGEX.finditer(text):
        norm = normalise_dose_string(m.group(0))
        if norm and norm not in doses:
            doses.append(norm)
    return doses


def normalise_passage(text: str) -> list[str]:
    """
    Normalise a passage:
    - lower case
    - all dashes / 'to' to '-'
    - remove all spaces
    - also create version with '/' removed
    """
    if not text:
        return ["", ""]
    p1 = re.sub(r"[-–—]|(?<=\d)\s*to\s*(?=\d)", "-", text)
    p1 = re.sub(r"\s+", "", p1.lower())
    p2 = p1.replace("/", "")
    return [p1, p2]


def verify(answer_text: str, passage_texts: list[str]) -> list[str]:
    """
    A dose is verified if its normalised string occurs as a substring
    of any normalised passage.
    Returns the list of unverified doses.
    """
    doses = extract_doses(answer_text)
    if not doses:
        return []

    norm_passages = []
    for p in passage_texts:
        norm_passages.extend(normalise_passage(p))

    unverified = []
    for d in doses:
        is_verified = any(d in np for np in norm_passages)
        if not is_verified:
            unverified.append(d)
    return unverified


class DoseGuardResult:
    def __init__(
        self,
        cleaned_text: str,
        removed_lines: list[str],
        unverified_doses: list[str],
        refused: bool = False,
        refusal_reason: Optional[str] = None,
    ):
        self.cleaned_text = cleaned_text
        self.removed_lines = removed_lines
        self.unverified_doses = unverified_doses
        self.refused = refused
        self.refusal_reason = refusal_reason

    def __iter__(self):
        return iter((self.cleaned_text, self.removed_lines, self.unverified_doses))

    def __getitem__(self, item):
        return (self.cleaned_text, self.removed_lines, self.unverified_doses)[item]

    def __repr__(self):
        return (
            f"DoseGuardResult(cleaned_text={repr(self.cleaned_text[:50])}, "
            f"removed_lines={len(self.removed_lines)}, "
            f"unverified_doses={self.unverified_doses}, refused={self.refused})"
        )


def apply(answer_text: str, passage_texts: list[str]) -> DoseGuardResult:
    """
    Remove every line that contains an unverified dose.
    If the cleaned answer has fewer than 15 words, return refused=true
    with refusal_reason 'dose_not_verified' and the standard safety message.
    """
    unverified = verify(answer_text, passage_texts)
    lines = answer_text.splitlines()

    if not unverified:
        return DoseGuardResult(
            cleaned_text=answer_text,
            removed_lines=[],
            unverified_doses=[],
            refused=False,
            refusal_reason=None,
        )

    cleaned_lines = []
    removed_lines = []

    for line in lines:
        line_doses = extract_doses(line)
        if any(d in unverified for d in line_doses):
            removed_lines.append(line)
        else:
            cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines).strip()
    words = cleaned_text.split()

    if len(words) < 15:
        refusal_msg = (
            "The guide text for this question could not be matched reliably. "
            "Please ask your local agriculture officer."
        )
        return DoseGuardResult(
            cleaned_text=refusal_msg,
            removed_lines=removed_lines,
            unverified_doses=unverified,
            refused=True,
            refusal_reason="dose_not_verified",
        )

    return DoseGuardResult(
        cleaned_text=cleaned_text,
        removed_lines=removed_lines,
        unverified_doses=unverified,
        refused=False,
        refusal_reason=None,
    )
