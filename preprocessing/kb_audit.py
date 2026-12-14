"""
KRISHI-INTELLIGENCE -- Knowledge Base Coverage Audit
====================================================
READ-ONLY coverage audit for RAG knowledge base.
Does NOT modify or overwrite chunks.json, embeddings.npy, index.faiss, or metadata.json.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import csv
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# ===========================================================================
# Configuration and Constants
# ===========================================================================

DATA_DIR = Path("data/processed/rag")
CHUNKS_FILE = DATA_DIR / "chunks.json"
INDEX_FILE = DATA_DIR / "faiss_index" / "index.faiss"

CSV_OUTPUT_FILE = DATA_DIR / "kb_audit.csv"
JSON_OUTPUT_FILE = DATA_DIR / "kb_audit_details.json"

CROP_TERMS = {
    'tomato': ['tomato'],
    'onion': ['onion'],
    'potato': ['potato'],
    'wheat': ['wheat'],
    'rice': ['rice', 'paddy'],
    'maize': ['maize', 'corn'],
    'chilli': ['chilli', 'chili', 'capsicum', 'chillies', 'chilies'],
    'cotton': ['cotton'],
    'sugarcane': ['sugarcane', 'sugar cane', 'sugarcanes'],
    'groundnut': ['groundnut', 'peanut'],
}

TOPIC_QUERIES = {
    'seed': 'Which {crop} seed variety or hybrid is recommended for sowing and what is the seed rate?',
    'fertilizer': 'What is the recommended fertilizer dose of nitrogen phosphorus and potash for {crop}?',
    'storage': 'How should {crop} be stored after harvest to prevent spoilage and what temperature and humidity are needed?',
    'disease': 'How to control diseases and pests of {crop} and which fungicide or spray is recommended?',
}

TOPIC_TERMS = {
    'seed': ['variety', 'varieties', 'hybrid', 'seed rate', 'sowing', 'seed', 'cultivar'],
    'fertilizer': ['nitrogen', 'phosphorus', 'potash', 'npk', 'fertilizer', 'fertiliser', 'kg/ha', 'kg per hectare', 'manure'],
    'storage': ['storage', 'store', 'stored', 'curing', 'humidity', 'temperature', 'shelf life', 'post-harvest', 'post harvest'],
    'disease': ['disease', 'blight', 'wilt', 'fungicide', 'spray', 'pest', 'control', 'rot', 'mildew', 'virus'],
}


def build_crop_regex(terms):
    """
    CHANGE 1: Plural-safe matching using r'\\b(?:term)(?:s|es)?\\b' (case-insensitive).
    """
    pattern_str = r"\b(?:" + "|".join(f"(?:{re.escape(t)})(?:s|es)?" for t in terms) + r")\b"
    return re.compile(pattern_str, re.IGNORECASE)


# ===========================================================================
# Main Audit Routine
# ===========================================================================

def main():
    print("=" * 70)
    print("KRISHI-INTELLIGENCE: Knowledge Base Coverage Audit")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # PART 1 - Load and sanity check
    # -----------------------------------------------------------------------
    print("\n[START] Part 1 -- Load and sanity check")
    
    if not CHUNKS_FILE.exists():
        print("ERROR: Chunks file not found at " + str(CHUNKS_FILE))
        sys.exit(1)
        
    if not INDEX_FILE.exists():
        print("ERROR: FAISS index file not found at " + str(INDEX_FILE))
        sys.exit(1)
        
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    index = faiss.read_index(str(INDEX_FILE))
    
    if index.ntotal != len(chunks):
        print(f"ERROR: index.ntotal ({index.ntotal}) != len(chunks) ({len(chunks)})")
        sys.exit(1)
        
    source_files = sorted(list(set(c["source"] for c in chunks)))
    print(f"Total chunks loaded: {len(chunks)}")
    print(f"FAISS index vectors: {index.ntotal}")
    print(f"Source filenames found ({len(source_files)}):")
    for s in source_files:
        print(f"  - {s}")
        
    print("[COMPLETED] Part 1 -- Load and sanity check")

    # -----------------------------------------------------------------------
    # PART 2 - Crop mention counts (with per-source counts)
    # -----------------------------------------------------------------------
    print("\n[START] Part 2 -- Crop mention counts")
    
    crop_chunk_counts = {}
    warnings = []
    total_chunks = len(chunks)
    
    print("\n" + f"{'Crop':<15} {'Chunks Mentioning It':<25} {'Percent of All Chunks':<22}")
    print("-" * 65)
    
    for crop, terms in CROP_TERMS.items():
        pattern = build_crop_regex(terms)
        matching_chunks = [c for c in chunks if pattern.search(c["text"])]
        count = len(matching_chunks)
        crop_chunk_counts[crop] = count
        pct = (count / total_chunks) * 100 if total_chunks > 0 else 0.0
        print(f"{crop:<15} {count:<25} {pct:.2f}%")
        
        # CHANGE 3: Per-source counts
        by_source = defaultdict(int)
        for c in matching_chunks:
            by_source[c["source"]] += 1
        for s in source_files:
            print(f"    - {s:<35}: {by_source[s]:>4} chunks")
            
        if count < 10:
            warnings.append(f"WARNING: {crop} has only {count} chunks (< 10 chunks).")
            
    print("-" * 65)
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  {w}")
            
    print("[COMPLETED] Part 2 -- Crop mention counts")

    # -----------------------------------------------------------------------
    # PART 3 - Audit queries
    # -----------------------------------------------------------------------
    print("\n[START] Part 3 -- Audit queries")
    print("Loading SentenceTransformer model all-MiniLM-L6-v2 (offline mode)...")
    model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    
    crops = list(CROP_TERMS.keys())
    topics = list(TOPIC_QUERIES.keys())
    
    results = []
    audit_details = []
    
    for crop in crops:
        crop_pattern = build_crop_regex(CROP_TERMS[crop])
        
        for topic in topics:
            query = TOPIC_QUERIES[topic].format(crop=crop)
            
            # Encode query
            q_emb = model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q_emb)
            
            # Search top 3
            scores, indices = index.search(q_emb, 3)
            top3_chunks = [chunks[idx] for idx in indices[0]]
            top3_scores = [float(s) for s in scores[0]]
            
            top1_score = top3_scores[0]
            mean_top3 = float(np.mean(top3_scores))
            top1_chunk_id = top3_chunks[0]["chunk_id"]
            top1_source = top3_chunks[0]["source"]
            top1_text = top3_chunks[0]["text"]
            
            topic_terms_compiled = [(t, re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE)) for t in TOPIC_TERMS[topic]]
            
            chunk_has_crop = []
            chunk_has_topic = []
            chunk_same = []
            
            for c in top3_chunks:
                text = c["text"]
                has_crop = bool(crop_pattern.search(text))
                matched_topic_terms = [t for t, p in topic_terms_compiled if p.search(text)]
                has_topic = (len(matched_topic_terms) >= 2)
                
                chunk_has_crop.append(has_crop)
                chunk_has_topic.append(has_topic)
                chunk_same.append(has_crop and has_topic)
                
            crop_hit = any(chunk_has_crop)
            topic_hit = any(chunk_has_topic)
            same_chunk = any(chunk_same)
            top1_has_crop = chunk_has_crop[0]
            top2_has_crop = chunk_has_crop[1]
            
            # CHANGE 2: Stricter grading
            # - GOOD : the TOP-1 or TOP-2 chunk contains a crop term AND at least 2 distinct topic terms, AND top1_score >= 0.40.
            # - WRONG_CROP : topic_hit is True but crop_hit is False in all top 3 chunks (system returning another crop's content).
            # - WEAK : crop_hit is True but the GOOD condition is not met.
            # - GAP : crop_hit is False AND topic_hit is False.
            is_good = (chunk_same[0] or chunk_same[1]) and (top1_score >= 0.40)
            if is_good:
                grade = "GOOD"
            elif crop_hit:
                grade = "WEAK"
            elif topic_hit:
                grade = "WRONG_CROP"
            else:
                grade = "GAP"
                
            res = {
                "crop": crop,
                "topic": topic,
                "query": query,
                "top1_score": top1_score,
                "mean_top3": mean_top3,
                "crop_hit": crop_hit,
                "topic_hit": topic_hit,
                "same_chunk": same_chunk,
                "top1_has_crop": top1_has_crop,
                "top2_has_crop": top2_has_crop,
                "grade": grade,
                "top1_chunk_id": top1_chunk_id,
                "top1_source": top1_source,
                "top1_text": top1_text,
                "top3_chunk_ids": [c["chunk_id"] for c in top3_chunks],
                "top3_details": [
                    {
                        "rank": i + 1,
                        "score": top3_scores[i],
                        "chunk_id": top3_chunks[i]["chunk_id"],
                        "source": top3_chunks[i]["source"],
                        "text": top3_chunks[i]["text"]
                    }
                    for i in range(3)
                ]
            }
            results.append(res)
            
            audit_details.append({
                "crop": crop,
                "topic": topic,
                "query": query,
                "grade": grade,
                "top1_score": top1_score,
                "mean_top3": mean_top3,
                "crop_hit": crop_hit,
                "topic_hit": topic_hit,
                "same_chunk": same_chunk,
                "top1_has_crop": top1_has_crop,
                "top2_has_crop": top2_has_crop,
                "top_chunks": res["top3_details"]
            })
            
    print(f"Audited {len(results)} queries across {len(crops)} crops and {len(topics)} topics.")
    print("[COMPLETED] Part 3 -- Audit queries")

    # -----------------------------------------------------------------------
    # PART 4 - Output
    # -----------------------------------------------------------------------
    print("\n[START] Part 4 -- Output")
    
    # 1. Print grid (CHANGE 4: shows GOOD, WEAK, WRONG_CROP, GAP)
    print("\nKnowledge Base Coverage Grid (10 Crops x 4 Topics):")
    header_str = f"{'Crop':<12} " + " ".join(f"{t.upper():<12}" for t in topics)
    print(header_str)
    print("-" * len(header_str))
    
    grid_lookup = {(r["crop"], r["topic"]): r["grade"] for r in results}
    for crop in crops:
        row_str = f"{crop:<12} " + " ".join(f"{grid_lookup[(crop, t)]:<12}" for t in topics)
        print(row_str)
        
    print("-" * len(header_str))
    
    # 2. Print non-GOOD details (CHANGE 4)
    non_good = [r for r in results if r["grade"] != "GOOD"]
    print(f"\nDetails for Non-GOOD Queries ({len(non_good)} queries):")
    print("=" * 80)
    for r in non_good:
        print(f"Crop: {r['crop']} | Topic: {r['topic']} | Grade: {r['grade']}")
        print(f"Query: {r['query']}")
        print(f"Top-1 Score: {r['top1_score']:.4f} | Source: {r['top1_source']}")
        clean_preview = r['top1_text'][:250].replace('\n', ' ')
        clean_preview = clean_preview.encode('ascii', 'replace').decode('ascii')
        print(f"Top-1 Chunk Preview: {clean_preview}...")
        print(f"Top-3 Chunk IDs: {', '.join(r['top3_chunk_ids'])}")
        print("-" * 80)
        
    # 3. Save CSV (with top1_has_crop and top2_has_crop)
    with open(CSV_OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "crop", "topic", "query", "top1_score", "mean_top3",
            "crop_hit", "topic_hit", "same_chunk", "top1_has_crop", "top2_has_crop",
            "grade", "top1_chunk_id"
        ])
        for r in results:
            writer.writerow([
                r["crop"],
                r["topic"],
                r["query"],
                f"{r['top1_score']:.4f}",
                f"{r['mean_top3']:.4f}",
                r["crop_hit"],
                r["topic_hit"],
                r["same_chunk"],
                r["top1_has_crop"],
                r["top2_has_crop"],
                r["grade"],
                r["top1_chunk_id"]
            ])
    print(f"Saved audit CSV to: {CSV_OUTPUT_FILE}")
    
    # 4. Save JSON details
    with open(JSON_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit_details, f, indent=2)
    print(f"Saved audit details JSON to: {JSON_OUTPUT_FILE}")
    
    print("[COMPLETED] Part 4 -- Output")

    # -----------------------------------------------------------------------
    # PART 5 - Summary
    # -----------------------------------------------------------------------
    print("\n[START] Part 5 -- Summary")
    
    total_good = sum(1 for r in results if r["grade"] == "GOOD")
    total_weak = sum(1 for r in results if r["grade"] == "WEAK")
    total_wrong_crop = sum(1 for r in results if r["grade"] == "WRONG_CROP")
    total_gap = sum(1 for r in results if r["grade"] == "GAP")
    
    # Per topic summary
    print("\nSummary by Topic:")
    print(f"{'Topic':<15} {'GOOD':<8} {'WEAK':<8} {'WRONG_CROP':<12} {'GAP':<8}")
    print("-" * 55)
    for t in topics:
        t_res = [r for r in results if r["topic"] == t]
        g = sum(1 for r in t_res if r["grade"] == "GOOD")
        w = sum(1 for r in t_res if r["grade"] == "WEAK")
        wc = sum(1 for r in t_res if r["grade"] == "WRONG_CROP")
        gp = sum(1 for r in t_res if r["grade"] == "GAP")
        print(f"{t:<15} {g:<8} {w:<8} {wc:<12} {gp:<8}")
    print("-" * 55)
    
    # Per crop summary
    print("\nSummary by Crop:")
    print(f"{'Crop':<15} {'GOOD':<8} {'WEAK':<8} {'WRONG_CROP':<12} {'GAP':<8}")
    print("-" * 55)
    crops_with_gap = []
    for c in crops:
        c_res = [r for r in results if r["crop"] == c]
        g = sum(1 for r in c_res if r["grade"] == "GOOD")
        w = sum(1 for r in c_res if r["grade"] == "WEAK")
        wc = sum(1 for r in c_res if r["grade"] == "WRONG_CROP")
        gp = sum(1 for r in c_res if r["grade"] == "GAP")
        print(f"{c:<15} {g:<8} {w:<8} {wc:<12} {gp:<8}")
        if gp > 0:
            crops_with_gap.append(c)
    print("-" * 55)
    
    print("\nCrops with at least one GAP:")
    if crops_with_gap:
        for c in crops_with_gap:
            print(f"  - {c}")
    else:
        print("  None (no crops have any GAP cells)")
        
    print("\n" + "=" * 50)
    print("KB AUDIT COMPLETE")
    print(f"Total queries: {len(results)}")
    print(f"GOOD: {total_good}  WEAK: {total_weak}  WRONG_CROP: {total_wrong_crop}  GAP: {total_gap}")
    print(f"Files saved: {CSV_OUTPUT_FILE}, {JSON_OUTPUT_FILE}")
    print("=" * 50)
    print("[COMPLETED] Part 5 -- Summary")


if __name__ == "__main__":
    main()
