"""
Crop-routed retriever for KRISHI-INTELLIGENCE knowledge base.
Loads chunk metadata and precomputed L2-normalized embeddings once,
and performs hybrid dense + BM25 retrieval with Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Tokenize text into lowercase alphanumeric words plus joined adjacent pairs (bigrams),
    so that e.g. 'plant hopper' matches 'planthopper' and 'leaf folder' matches 'leaffolder'.
    """
    words = re.findall(r"\b[a-z0-9]+\b", text.lower())
    bigrams = [words[i] + words[i + 1] for i in range(len(words) - 1)]
    return words + bigrams


class CropRetriever:
    def __init__(self, kb_dir: str | Path | None = None, model_name: str = "all-MiniLM-L6-v2"):
        if kb_dir is None:
            self.kb_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "rag" / "crop_kb"
        else:
            self.kb_dir = Path(kb_dir)

        chunks_path = self.kb_dir / "chunks.json"
        embeddings_path = self.kb_dir / "embeddings.npy"

        if not chunks_path.exists() or not embeddings_path.exists():
            raise FileNotFoundError(
                f"Knowledge base files not found in {self.kb_dir}. "
                f"Run preprocessing/build_crop_kb.py first."
            )

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.embeddings = np.load(embeddings_path).astype(np.float32)

        # Index chunk positions per crop
        self.crop_indices: dict[str, list[int]] = {}
        for idx, chunk in enumerate(self.chunks):
            c = chunk["crop"].lower()
            if c not in self.crop_indices:
                self.crop_indices[c] = []
            self.crop_indices[c].append(idx)

        # Build BM25 index per crop at load time
        self.crop_bm25: dict[str, BM25Okapi] = {}
        for c, indices in self.crop_indices.items():
            corpus = [tokenize(self.chunks[i]["text"]) for i in indices]
            self.crop_bm25[c] = BM25Okapi(corpus)

        # Preload sentence transformer model
        self.model = SentenceTransformer(model_name)

    def retrieve(self, crop: str, query: str, k: int = 8) -> list[dict]:
        c_lower = crop.lower()
        if c_lower not in self.crop_indices:
            valid_crops = sorted(list(self.crop_indices.keys()))
            raise ValueError(f"Unknown crop: '{crop}'. Supported crops: {valid_crops}")

        indices = self.crop_indices[c_lower]
        if not indices:
            return []

        N = len(indices)

        # 1. Dense retrieval (cosine similarity with L2 normalized embeddings)
        q_emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            q_emb = q_emb / norm

        crop_embeddings = self.embeddings[indices]
        dense_scores = np.dot(crop_embeddings, q_emb.T).flatten()

        # 1-based ranks for dense (highest score = rank 1)
        dense_order = np.argsort(-dense_scores)
        dense_ranks = np.empty(N, dtype=np.int32)
        dense_ranks[dense_order] = np.arange(1, N + 1)

        # 2. BM25 retrieval
        query_tokens = tokenize(query)
        bm25_scores = np.array(self.crop_bm25[c_lower].get_scores(query_tokens), dtype=np.float32)

        # 1-based ranks for BM25 (highest score = rank 1)
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks = np.empty(N, dtype=np.int32)
        bm25_ranks[bm25_order] = np.arange(1, N + 1)

        # 3. Reciprocal Rank Fusion: score = 1/(60+rank_dense) + 1/(60+rank_bm25)
        rrf_scores = (1.0 / (60.0 + dense_ranks)) + (1.0 / (60.0 + bm25_ranks))

        # Top k based on RRF scores
        top_k_local = np.argsort(-rrf_scores)[:k]

        results = []
        for local_idx in top_k_local:
            global_idx = indices[local_idx]
            chunk = self.chunks[global_idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "crop": chunk["crop"],
                "source": chunk["source"],
                "pages": chunk["pages"],
                "text": chunk["text"],
                "word_count": chunk.get("word_count", len(chunk["text"].split())),
                "banned_mentions": chunk.get("banned_mentions", []),
                "score": float(rrf_scores[local_idx]),
                "dense_score": float(dense_scores[local_idx]),
                "bm25_score": float(bm25_scores[local_idx]),
                "rrf_score": float(rrf_scores[local_idx]),
            })

        return results
