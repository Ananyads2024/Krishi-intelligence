"""
KRISHI-INTELLIGENCE -- Knowledge Base Chunk Tagging Pipeline
============================================================
Computes crop counts, crop tags, primary crop, and topic tags for all RAG chunks.
Saves data/processed/rag/chunk_tags.json and data/processed/rag/chunk_coverage.csv.
"""

from pathlib import Path
import sys
import json
import csv

# Add project root to sys.path
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.rag.crop_config import (
    CROP_TERMS,
    TOPIC_TERMS,
    count_crop_mentions,
    topic_term_hits,
)

DATA_DIR = Path("data/processed/rag")
CHUNKS_FILE = DATA_DIR / "chunks.json"
CHUNK_TAGS_FILE = DATA_DIR / "chunk_tags.json"
COVERAGE_CSV_FILE = DATA_DIR / "chunk_coverage.csv"


def main():
    if not CHUNKS_FILE.exists():
        print(f"ERROR: Chunks file not found at {CHUNKS_FILE}")
        sys.exit(1)

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    sources = sorted(list(set(c["source"] for c in chunks)))
    crops = list(CROP_TERMS.keys())
    topics = list(TOPIC_TERMS.keys())

    # Tag every chunk
    chunk_tags_list = []
    for c in chunks:
        text = c["text"]
        crop_counts = count_crop_mentions(text)
        crop_tags = [crop for crop, cnt in crop_counts.items() if cnt >= 3]

        total_crop_counts = sum(crop_counts.values())
        if total_crop_counts > 0:
            sorted_crops = sorted(crop_counts.items(), key=lambda x: x[1], reverse=True)
            best_crop, best_cnt = sorted_crops[0]
            second_cnt = sorted_crops[1][1] if len(sorted_crops) > 1 else 0

            # primary_crop: highest count if count >= 3 AND >= 50% of sum of all crop counts, else null
            if (best_cnt >= 3) and (best_cnt >= 0.5 * total_crop_counts) and (best_cnt > second_cnt):
                primary_crop = best_crop
            else:
                primary_crop = None
        else:
            primary_crop = None

        topic_tags = [topic for topic in topics if topic_term_hits(text, topic) >= 2]

        chunk_tags_list.append({
            "chunk_id": c["chunk_id"],
            "source": c["source"],
            "crop_counts": crop_counts,
            "crop_tags": crop_tags,
            "primary_crop": primary_crop,
            "topic_tags": topic_tags,
            "_text": text,
        })

    # Save data/processed/rag/chunk_tags.json in SAME ORDER as chunks.json (without _text)
    tags_to_save = [
        {
            "chunk_id": item["chunk_id"],
            "source": item["source"],
            "crop_counts": item["crop_counts"],
            "crop_tags": item["crop_tags"],
            "primary_crop": item["primary_crop"],
            "topic_tags": item["topic_tags"],
        }
        for item in chunk_tags_list
    ]
    with open(CHUNK_TAGS_FILE, "w", encoding="utf-8") as f:
        json.dump(tags_to_save, f, indent=2)

    total_chunks = len(chunks)
    generic_chunks = [item for item in chunk_tags_list if len(item["crop_tags"]) == 0]
    num_generic = len(generic_chunks)
    pct_generic = (num_generic / total_chunks) * 100 if total_chunks > 0 else 0.0
    tagged_chunks_count = total_chunks - num_generic

    # -----------------------------------------------------------------------
    # TABLE 1: Per crop summary
    # -----------------------------------------------------------------------
    print("=" * 95)
    print("TABLE 1: Crop Chunk Tagging Summary")
    print("=" * 95)

    header_t1 = f"{'Crop':<12} {'Mentions (>=1)':<16} {'Tagged (>=3)':<14} {'Primary Crop':<14} " + " ".join(f"{s:<30}" for s in sources)
    print(header_t1)
    print("-" * len(header_t1))

    for crop in crops:
        mentions_any = sum(1 for item in chunk_tags_list if item["crop_counts"][crop] >= 1)
        tagged_cnt = sum(1 for item in chunk_tags_list if crop in item["crop_tags"])
        primary_cnt = sum(1 for item in chunk_tags_list if item["primary_crop"] == crop)

        src_tagged_counts = [
            sum(1 for item in chunk_tags_list if crop in item["crop_tags"] and item["source"] == s)
            for s in sources
        ]
        src_str = " ".join(f"{cnt:<30}" for cnt in src_tagged_counts)
        print(f"{crop:<12} {mentions_any:<16} {tagged_cnt:<14} {primary_cnt:<14} {src_str}")

    print("-" * len(header_t1))

    # -----------------------------------------------------------------------
    # TABLE 2: 10 crop x 4 topic matrix
    # -----------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("TABLE 2: Crop x Topic Tag Coverage Matrix (crop_tags & topic_tags)")
    print("=" * 95)

    header_t2 = f"{'Crop':<12} " + " ".join(f"{t.upper():<14}" for t in topics)
    print(header_t2)
    print("-" * len(header_t2))

    cells_empty = 0
    cells_thin = 0
    cells_ok = 0

    matrix = {}
    for crop in crops:
        matrix[crop] = {}
        row_display = []
        for topic in topics:
            cnt = sum(1 for item in chunk_tags_list if crop in item["crop_tags"] and topic in item["topic_tags"])
            matrix[crop][topic] = cnt
            if cnt == 0:
                cells_empty += 1
                disp = "0 (EMPTY)"
            elif cnt in (1, 2):
                cells_thin += 1
                disp = f"{cnt} (THIN)"
            else:
                cells_ok += 1
                disp = f"{cnt}"
            row_display.append(disp)
        print(f"{crop:<12} " + " ".join(f"{disp:<14}" for disp in row_display))

    print("-" * len(header_t2))

    # Save matrix to data/processed/rag/chunk_coverage.csv
    with open(COVERAGE_CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["crop"] + topics)
        for crop in crops:
            writer.writerow([crop] + [matrix[crop][t] for t in topics])

    # Generic chunks printout
    print(f"\nGeneric chunks (no crop tag): {num_generic} ({pct_generic:.2f}% of all chunks)")
    print(f"Chunks with at least one crop tag: {tagged_chunks_count} ({100.0 - pct_generic:.2f}% of all chunks)")

    # -----------------------------------------------------------------------
    # Primary Crop Verification Previews
    # -----------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("Primary Crop Sample Previews (up to 2 chunks per crop):")
    print("=" * 95)

    for crop in crops:
        p_chunks = [item for item in chunk_tags_list if item["primary_crop"] == crop][:2]
        print(f"\nCROP: {crop} ({len(p_chunks)} sample{'s' if len(p_chunks) != 1 else ''} shown):")
        if not p_chunks:
            print("  (No chunks found where this crop is primary)")
        for idx, item in enumerate(p_chunks, 1):
            clean_text = item["_text"][:200].replace("\n", " ")
            clean_text = clean_text.encode("ascii", "replace").decode("ascii")
            print(f"  [{idx}] Chunk ID: {item['chunk_id']} | Source: {item['source']}")
            print(f"      \"{clean_text}...\"")

    # Final summary block
    print("\n" + "=" * 60)
    print("CHUNK TAGGING COMPLETE")
    print(f"Chunks tagged: {tagged_chunks_count} | Generic (no crop tag): {num_generic}")
    print(f"Cells EMPTY: {cells_empty} | THIN: {cells_thin} | OK (3 or more): {cells_ok}")
    print("=" * 60)


if __name__ == "__main__":
    main()
