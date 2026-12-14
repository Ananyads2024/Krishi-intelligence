import json
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from backend.config import FAISS_INDEX_PATH, CHUNKS_JSON_PATH

_index    = None
_chunks   = None
_embedder = None

EMBEDDER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _load():
    global _index, _chunks, _embedder
    if _index is not None:
        return
    _index = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(CHUNKS_JSON_PATH, encoding="utf-8") as f:
        _chunks = json.load(f)
    _embedder = SentenceTransformer(EMBEDDER_NAME)


def search(query: str, top_k: int = 5) -> list:
    _load()
    vec = _embedder.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, idxs = _index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        chunk = _chunks[idx].copy()
        chunk["score"] = float(score)
        results.append(chunk)
    return results


def build_answer(disease_name: str) -> dict:
    """Return treatment + prevention tips for a disease."""
    query = f"treatment prevention {disease_name}"
    hits  = search(query, top_k=5)
    treatment  = []
    prevention = []
    for h in hits:
        txt = h.get("text", "")
        if re.search(r"\b(treat|spray|fungicid|pesticide|apply|use)\b", txt, re.I):
            treatment.append(txt[:400])
        elif re.search(r"\b(prevent|avoid|resistant|rotation|sanit)\b", txt, re.I):
            prevention.append(txt[:400])
    return {
        "treatment":  treatment[:3]  or ["No specific treatment found in knowledge base."],
        "prevention": prevention[:2] or ["No specific prevention tips found in knowledge base."],
        "sources":    [h.get("source", "") for h in hits[:3]],
    }
