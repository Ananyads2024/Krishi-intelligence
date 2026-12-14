"""
KRISHI-INTELLIGENCE -- Shared RAG Crop & Topic Configurations
=============================================================
Shared constants and text-matching utilities for crops and agricultural topics.
No printing is performed in this module.
"""

import re

CROP_TERMS = {
    'tomato': ['tomato'],
    'onion': ['onion'],
    'potato': ['potato'],
    'wheat': ['wheat'],
    'rice': ['rice', 'paddy'],
    'maize': ['maize', 'corn'],
    'chilli': ['chilli', 'chili', 'chillies', 'chilies', 'capsicum'],
    'cotton': ['cotton'],
    'sugarcane': ['sugarcane', 'sugar cane', 'sugarcanes'],
    'groundnut': ['groundnut', 'peanut'],
}

TOPIC_TERMS = {
    'seed': ['variety', 'varieties', 'hybrid', 'seed rate', 'sowing', 'seed', 'cultivar'],
    'fertilizer': ['nitrogen', 'phosphorus', 'potash', 'npk', 'fertilizer', 'fertiliser', 'kg/ha', 'kg per hectare', 'manure'],
    'storage': ['storage', 'store', 'stored', 'curing', 'humidity', 'temperature', 'shelf life', 'post-harvest', 'post harvest'],
    'disease': ['disease', 'blight', 'wilt', 'fungicide', 'spray', 'pest', 'control', 'rot', 'mildew', 'virus'],
}

# Pre-compiled regex patterns for each crop: r'\b(?:term1|term2)(?:s|es)?\b' (case-insensitive)
CROP_REGEXES = {
    crop: re.compile(
        r"\b(?:" + "|".join(f"(?:{re.escape(t)})(?:s|es)?" for t in terms) + r")\b",
        re.IGNORECASE,
    )
    for crop, terms in CROP_TERMS.items()
}

# Pre-compiled word-boundary regexes for topic terms: r'\b' + re.escape(term) + r'\b'
TOPIC_REGEXES = {
    topic: [
        re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for term in terms
    ]
    for topic, terms in TOPIC_TERMS.items()
}


def count_crop_mentions(text: str) -> dict:
    """
    Count occurrences (regex matches) of each crop in text.
    Returns a dict {crop: number_of_matches}.
    """
    if not text:
        return {crop: 0 for crop in CROP_TERMS}
    return {
        crop: len(pattern.findall(text))
        for crop, pattern in CROP_REGEXES.items()
    }


def topic_term_hits(text: str, topic: str) -> int:
    """
    Count the number of DISTINCT topic terms found in text.
    Uses word-boundary regex so 'rot' does not match 'rotation'.
    """
    if not text or topic not in TOPIC_REGEXES:
        return 0
    return sum(
        1 for pat in TOPIC_REGEXES[topic]
        if pat.search(text)
    )
