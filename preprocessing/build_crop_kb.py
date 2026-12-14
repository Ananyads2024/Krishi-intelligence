r"""
KRISHI-INTELLIGENCE -- Crop-Routed Knowledge Base Builder
=========================================================
Builds a crop-routed knowledge base from ICAR PDFs:
1. Horticulture guide (data/raw/icar_pdfs/horticulture_crop_guide.pdf)
   - tomato: 71-76
   - chilli: 87-91
   - potato: 148-151
   - onion: 163-168 (on page 168 keep only text before line starting with 'Garlic (Allium sativum)')
2. Agriculture guide (data/raw/icar_pdfs/master_crop_guide.pdf)
   - Automatically derives ranges for rice, maize, wheat, groundnut, cotton.
   - Detects all crop headings matching pattern r'^\s*([A-Z][A-Z \-/]{2,30})\s*\(\s*[A-Z][a-z]+\s+[a-z]+'
   - Prints all detected headings with their pages.
   - Warns if any derived chapter exceeds 60 pages.
3. Supplements (data/raw/supplements/*.pdf):
   - Added if present with format <publisher>_<crop>_<topic>.pdf (pages='all').

Chunking:
- 350-word windows with 50-word overlap (stride 300).
- Chunks never contain text from outside the crop's page range.
- Records chunk_id, crop, source, pages, text, word_count, banned_mentions.

Artifacts saved:
- data/processed/rag/crop_kb/chunks.json
- data/processed/rag/crop_kb/embeddings.npy (L2 normalized)
- data/processed/rag/crop_kb/ranges.json
- data/processed/rag/crop_kb/banned_actives.json
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import re
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer

from models.rag.crop_config import TOPIC_TERMS, topic_term_hits
from models.rag.crop_retriever import CropRetriever

# Subheadings to check for Part 3 validation table
SUBHEADINGS = [
    "Varieties",
    "Soil",
    "Season",
    "Seed rate",
    "Seed treatment",
    "Spacing",
    "Application of fertilizers",
    "Plant protection",
    "Pests",
    "Diseases",
    "Harvesting",
    "Yield",
]

# Banned actives list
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

BANNED_NOTE = (
    "Conservative blocklist. Cross-check against the current official CIB&RC / DPPQS list. "
    "Monocrotophos is banned on vegetables; some methomyl formulations are banned and methyl parathion is restricted."
)

BANNED_PATTERNS = {
    active: re.compile(r"\b" + re.escape(active) + r"\b", re.IGNORECASE)
    for active in BANNED_ACTIVES
}

QUERIES = {
    "seed": "Which variety, season and seed rate are recommended?",
    "fertilizer": "What fertilizer dose is recommended?",
    "disease": "How to control diseases and pests?",
    "storage": "How should the harvest be stored?",
}


def sanitize_ascii(text: str) -> str:
    """Sanitize string for ASCII-only console display."""
    return text.encode("ascii", "replace").decode("ascii")


def derive_agriculture_ranges(master_pdf_path: Path):
    """
    Derive page ranges for RICE, MAIZE, WHEAT, GROUNDNUT, COTTON from master_crop_guide.pdf.
    Prints all detected headings.
    Returns: dict {crop: (start_page, end_page)}, detected_headings list.
    """
    doc = fitz.open(str(master_pdf_path))
    prefix_re = re.compile(r"^\s*(?:(?:\(?[\divxIVX]+\)?\.?|[A-Z]\.)\s*)?")
    latin_re = re.compile(r"^([A-Z][A-Z \-/]{2,30})\s*\(\s*[A-Z][a-z]+\s+[a-z]+")

    detected_headings = []  # list of (page_num, clean_crop_name, raw_line)

    for idx, page in enumerate(doc):
        p_num = idx + 1
        lines = page.get_text().splitlines()
        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue
            stripped = prefix_re.sub("", line_str).strip()
            m = latin_re.match(stripped)
            if m:
                crop_name = m.group(1).strip()
                detected_headings.append((p_num, crop_name, line_str))
                break
            elif "CLIMATE REQUIREMENT OF COTTON" in line_str:
                detected_headings.append((p_num, "COTTON", line_str))
                break

    print("================================================================================")
    print("ALL DETECTED HEADINGS IN MASTER CROP GUIDE")
    print("================================================================================")
    for p, name, raw_l in detected_headings:
        print(f"Page {p:3d}: {name:<26} | {sanitize_ascii(raw_l)}")
    print(f"Total headings detected: {len(detected_headings)}")
    print()

    # Targets to record first page
    targets = {
        "rice": "RICE",
        "maize": "MAIZE",
        "wheat": "WHEAT",
        "groundnut": "GROUNDNUT",
        "cotton": "COTTON",
    }

    derived_ranges = {}
    total_pages = doc.page_count
    doc.close()

    for crop_key, crop_target in targets.items():
        # Find index in detected_headings of the first occurrence of this target
        match_idx = None
        for i, (p, name, _) in enumerate(detected_headings):
            if name.upper() == crop_target.upper():
                match_idx = i
                break

        if match_idx is None:
            raise RuntimeError(f"Target crop '{crop_target}' not found in master_crop_guide headings.")

        start_page = detected_headings[match_idx][0]

        # Chapter ends on page before next detected heading on a later page
        end_page = total_pages
        for next_i in range(match_idx + 1, len(detected_headings)):
            next_page = detected_headings[next_i][0]
            if next_page > start_page:
                end_page = next_page - 1
                break

        chapter_len = end_page - start_page + 1
        if chapter_len > 60:
            print(f"WARNING: Derived chapter for '{crop_key}' is {chapter_len} pages (> 60 pages).")

        derived_ranges[crop_key] = (start_page, end_page)

    return derived_ranges, detected_headings


def extract_crop_chunks(doc, crop: str, source_filename: str, start_page: int, end_page: int, start_chunk_idx: int = 0):
    """
    Extract text across page range [start_page, end_page] and split into windows
    of 350 words with 50 words of overlap (stride 300).
    For onion: on page 168 keep only text before line starting with 'Garlic (Allium sativum)'.
    Returns: chunks list, total_words int, first_line str, full_text str.
    """
    words_info = []  # list of (word_str, page_num, ends_with_newline)
    first_non_empty_line = None
    all_lines = []

    for p in range(start_page, end_page + 1):
        page_text = doc[p - 1].get_text()
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        stopped_early = False
        for line in lines:
            if crop == "onion" and p == 168 and line.startswith("Garlic (Allium sativum)"):
                stopped_early = True
                break
            if crop == "chilli" and p == 92 and re.match(r"^\s*5\.\s+Capsicum", line, re.IGNORECASE):
                stopped_early = True
                break
            if first_non_empty_line is None:
                first_non_empty_line = line
            all_lines.append(line)
            w_list = line.split()
            for i, w in enumerate(w_list):
                words_info.append((w, p, (i == len(w_list) - 1)))
        if stopped_early:
            break

    if first_non_empty_line is None:
        first_non_empty_line = ""

    total_words = len(words_info)
    full_text = "\n".join(all_lines)

    stride = 300
    window_size = 350
    chunks = []

    for idx, start_idx in enumerate(range(0, total_words, stride)):
        slice_items = words_info[start_idx : start_idx + window_size]
        if not slice_items:
            continue

        # Reconstruct text preserving original line breaks
        tokens = []
        pages_seen = set()
        for w, p, is_nl in slice_items:
            tokens.append(w)
            tokens.append("\n" if is_nl else " ")
            pages_seen.add(p)

        chunk_text = "".join(tokens).strip()
        sorted_pages = sorted(list(pages_seen))
        if len(sorted_pages) == 1:
            pages_str = str(sorted_pages[0])
        else:
            pages_str = f"{sorted_pages[0]}-{sorted_pages[-1]}"

        # Scan for banned actives
        banned_found = []
        for active, pat in BANNED_PATTERNS.items():
            if pat.search(chunk_text):
                banned_found.append(active)

        chunk_dict = {
            "chunk_id": f"{crop}_chunk_{start_chunk_idx + idx}",
            "crop": crop,
            "source": source_filename,
            "pages": pages_str,
            "text": chunk_text,
            "word_count": len(chunk_text.split()),
            "banned_mentions": banned_found,
        }
        chunks.append(chunk_dict)

    return chunks, total_words, first_non_empty_line, full_text


def extract_supplement_chunks(pdf_path: Path, crop: str, start_chunk_idx: int = 0):
    """
    Extract text from a supplement PDF across all pages.
    Returns: chunks list, total_words int.
    """
    doc = fitz.open(str(pdf_path))
    words_info = []

    for p in range(1, doc.page_count + 1):
        page_text = doc[p - 1].get_text()
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        for line in lines:
            w_list = line.split()
            for i, w in enumerate(w_list):
                words_info.append((w, p, (i == len(w_list) - 1)))
    doc.close()

    total_words = len(words_info)
    stride = 300
    window_size = 350
    chunks = []

    for idx, start_idx in enumerate(range(0, total_words, stride)):
        slice_items = words_info[start_idx : start_idx + window_size]
        if not slice_items:
            continue

        tokens = []
        for w, p, is_nl in slice_items:
            tokens.append(w)
            tokens.append("\n" if is_nl else " ")

        chunk_text = "".join(tokens).strip()

        banned_found = []
        for active, pat in BANNED_PATTERNS.items():
            if pat.search(chunk_text):
                banned_found.append(active)

        chunk_dict = {
            "chunk_id": f"{crop}_chunk_{start_chunk_idx + idx}",
            "crop": crop,
            "source": pdf_path.name,
            "pages": "all",
            "text": chunk_text,
            "word_count": len(chunk_text.split()),
            "banned_mentions": banned_found,
        }
        chunks.append(chunk_dict)

    return chunks, total_words


def print_chapter_boundaries(hort_doc, master_doc, ranges_dict):
    """
    For every crop print the last 5 non-empty lines of its final page
    and the first 8 non-empty lines of the NEXT page, so user can verify chapter boundaries.
    """
    print("================================================================================")
    print("CHAPTER BOUNDARY VERIFICATION (LAST 5 LINES OF FINAL PAGE & FIRST 8 OF NEXT PAGE)")
    print("================================================================================")

    for crop, rinfo in ranges_dict.items():
        doc = hort_doc if rinfo["source"] == "horticulture_crop_guide.pdf" else master_doc
        end_p = rinfo["end_page"]
        next_p = end_p + 1

        final_page_lines = [l.strip() for l in doc[end_p - 1].get_text().splitlines() if l.strip()]
        last_5 = final_page_lines[-5:] if len(final_page_lines) >= 5 else final_page_lines

        if next_p <= doc.page_count:
            next_page_lines = [l.strip() for l in doc[next_p - 1].get_text().splitlines() if l.strip()]
            first_8 = next_page_lines[:8]
        else:
            first_8 = ["(End of document reached)"]

        print(f"\n--- Crop: {crop.upper()} | Final Page: {end_p} (source: {rinfo['source']}) ---")
        print(f"Last {len(last_5)} non-empty lines of final page {end_p}:")
        for idx, line in enumerate(last_5, 1):
            print(f"  [{idx}] {sanitize_ascii(line)}")

        print(f"First {len(first_8)} non-empty lines of NEXT page {next_p}:")
        for idx, line in enumerate(first_8, 1):
            print(f"  [{idx}] {sanitize_ascii(line)}")
    print()


def print_onion_boundary_lines(hort_doc):
    """
    Print the first 12 non-empty lines of horticulture_crop_guide.pdf
    pages 160, 161, 162, 163, 164, 167, 168, 169 and 170.
    """
    print("================================================================================")
    print("HORTICULTURE CROP GUIDE: ONION BOUNDARY INSPECTION (PAGES 160-164, 167-170)")
    print("================================================================================")
    pages_to_check = [160, 161, 162, 163, 164, 167, 168, 169, 170]
    for p in pages_to_check:
        print(f"\n--- Page {p} ---")
        lines = [l.strip() for l in hort_doc[p - 1].get_text().splitlines() if l.strip()][:12]
        for idx, line in enumerate(lines, 1):
            print(f"  [{idx:2d}] {sanitize_ascii(line)}")
    print()


def main():
    root_dir = PROJECT_ROOT
    raw_dir = root_dir / "data" / "raw" / "icar_pdfs"
    hort_pdf_path = raw_dir / "horticulture_crop_guide.pdf"
    master_pdf_path = raw_dir / "master_crop_guide.pdf"

    out_dir = root_dir / "data" / "processed" / "rag" / "crop_kb"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print("BUILDING CROP-ROUTED KNOWLEDGE BASE")
    print("================================================================================")

    # 1. Fixed ranges for horticulture guide (Chilli updated to 87-92, Onion 163-168)
    fixed_ranges = {
        "tomato": (71, 76),
        "chilli": (87, 92),
        "potato": (148, 151),
        "onion": (163, 168),
    }

    # 2. Derive ranges for agriculture guide
    derived_ranges, _ = derive_agriculture_ranges(master_pdf_path)

    print("DERIVED AGRICULTURE RANGES:")
    for c, (s, e) in derived_ranges.items():
        print(f"  {c:<12}: Pages {s:3d} to {e:3d} ({e - s + 1:2d} pages)")
    print()

    # Open PDFs
    hort_doc = fitz.open(str(hort_pdf_path))
    master_doc = fitz.open(str(master_pdf_path))

    # All crops in specified order
    ordered_crops = [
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

    ranges_dict = {}
    all_chunks = []
    crop_stats = {}

    for crop in ordered_crops:
        if crop in fixed_ranges:
            source = "horticulture_crop_guide.pdf"
            start_p, end_p = fixed_ranges[crop]
            doc = hort_doc
        else:
            source = "master_crop_guide.pdf"
            start_p, end_p = derived_ranges[crop]
            doc = master_doc

        ranges_dict[crop] = {
            "source": source,
            "start_page": start_p,
            "end_page": end_p,
        }

        chunks, total_words, first_line, full_text = extract_crop_chunks(
            doc, crop, source, start_p, end_p, start_chunk_idx=0
        )
        all_chunks.extend(chunks)

        # Check subheadings
        found_subs = []
        full_text_lower = full_text.lower()
        for sub in SUBHEADINGS:
            if sub.lower() in full_text_lower:
                found_subs.append(sub)

        # Count chunks with banned mentions
        banned_count = sum(1 for c in chunks if c["banned_mentions"])

        crop_stats[crop] = {
            "source": source,
            "pages": f"{start_p}-{end_p}",
            "chunks_count": len(chunks),
            "total_words": total_words,
            "first_line": first_line,
            "subheadings": found_subs,
            "banned_chunks": banned_count,
            "chunks": chunks,
        }

    # 3. Process Supplements if data/raw/supplements/*.pdf exist
    supplements_dir = root_dir / "data" / "raw" / "supplements"
    if supplements_dir.exists():
        supplement_pdfs = sorted(list(supplements_dir.glob("*.pdf")))
        if supplement_pdfs:
            print(f"Found {len(supplement_pdfs)} supplement PDF(s) in {supplements_dir}:")
            for supp_path in supplement_pdfs:
                parts = supp_path.stem.split("_")
                # Format: <publisher>_<crop>_<topic>.pdf -> e.g. tnau_tomato_storage.pdf
                if len(parts) < 3:
                    print(f"  [SKIPPED] {supp_path.name}: does not match <publisher>_<crop>_<topic>.pdf format.")
                    continue
                supp_crop = parts[1].lower()
                if supp_crop not in ordered_crops:
                    print(f"  [SKIPPED] {supp_path.name}: crop '{supp_crop}' is not among supported crops.")
                    continue

                curr_crop_chunk_count = len(crop_stats[supp_crop]["chunks"])
                supp_chunks, supp_words = extract_supplement_chunks(
                    supp_path, supp_crop, start_chunk_idx=curr_crop_chunk_count
                )
                all_chunks.extend(supp_chunks)
                crop_stats[supp_crop]["chunks"].extend(supp_chunks)
                crop_stats[supp_crop]["chunks_count"] += len(supp_chunks)
                crop_stats[supp_crop]["total_words"] += supp_words
                print(f"  [ADDED] {supp_path.name} -> {len(supp_chunks)} chunks added for '{supp_crop}'.")
    else:
        print("No supplements directory found (data/raw/supplements does not exist).")

    # Boundary verification printout (Part 0 b)
    print_chapter_boundaries(hort_doc, master_doc, ranges_dict)

    hort_doc.close()
    master_doc.close()

    # Save banned_actives.json
    banned_actives_path = out_dir / "banned_actives.json"
    banned_payload = {
        "banned_or_restricted_actives": BANNED_ACTIVES,
        "note": BANNED_NOTE,
    }
    with open(banned_actives_path, "w", encoding="utf-8") as f:
        json.dump(banned_payload, f, indent=2)

    # Save ranges.json
    ranges_path = out_dir / "ranges.json"
    with open(ranges_path, "w", encoding="utf-8") as f:
        json.dump(ranges_dict, f, indent=2)

    # Save chunks.json
    chunks_path = out_dir / "chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"\nSaved {len(all_chunks)} total chunks to {chunks_path}")

    # Print chunks per crop (Part 0 d)
    print("\n--- Chunks per Crop ---")
    for crop in ordered_crops:
        c_count = sum(1 for c in all_chunks if c["crop"] == crop)
        print(f"  {crop:<12}: {c_count:3d} chunks")
    print()

    # Verification: last 200 characters of final chunk of chilli and onion
    print("================================================================================")
    print("VERIFICATION: LAST 200 CHARACTERS OF FINAL CHUNK FOR CHILLI AND ONION")
    print("================================================================================")
    chilli_chunks = [c for c in all_chunks if c["crop"] == "chilli"]
    onion_chunks = [c for c in all_chunks if c["crop"] == "onion"]
    if chilli_chunks:
        last_chilli_chunk = chilli_chunks[-1]
        print(f"Chilli final chunk: {last_chilli_chunk['chunk_id']} (Pages: {last_chilli_chunk['pages']}, Words: {last_chilli_chunk['word_count']})")
        print(f"Last 200 characters:\n{repr(sanitize_ascii(last_chilli_chunk['text'][-200:]))}\n")
    if onion_chunks:
        last_onion_chunk = onion_chunks[-1]
        print(f"Onion final chunk: {last_onion_chunk['chunk_id']} (Pages: {last_onion_chunk['pages']}, Words: {last_onion_chunk['word_count']})")
        print(f"Last 200 characters:\n{repr(sanitize_ascii(last_onion_chunk['text'][-200:]))}\n")

    # Embed chunk texts with SentenceTransformer
    print("Generating sentence embeddings using 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts_to_embed = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts_to_embed, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms

    embeddings_path = out_dir / "embeddings.npy"
    np.save(embeddings_path, embeddings)
    print(f"Saved L2-normalized embeddings array shape {embeddings.shape} to {embeddings_path}\n")

    # =========================================================================
    # PART 3 - VALIDATION PRINTOUT
    # =========================================================================
    print("================================================================================")
    print("PART 3: CROP KNOWLEDGE BASE SUMMARY TABLE")
    print("================================================================================")
    headers = [
        "Crop",
        "Source",
        "Pages",
        "Chunks",
        "Words",
        "First Line",
        "Sub-Headings Found",
        "Banned Mentions",
    ]
    print(f"{headers[0]:<10} | {headers[1]:<28} | {headers[2]:<8} | {headers[3]:<6} | {headers[4]:<7} | {headers[5]:<30} | {headers[6]:<35} | {headers[7]}")
    print("-" * 155)

    for crop in ordered_crops:
        st = crop_stats[crop]
        first_l = sanitize_ascii(st["first_line"])
        if len(first_l) > 30:
            first_l = first_l[:27] + "..."
        subs_str = ", ".join(st["subheadings"]) if st["subheadings"] else "None"
        if len(subs_str) > 35:
            subs_str = subs_str[:32] + "..."
        print(
            f"{crop:<10} | {st['source']:<28} | {st['pages']:<8} | {st['chunks_count']:<6} | "
            f"{st['total_words']:<7} | {first_l:<30} | {subs_str:<35} | {st['banned_chunks']}"
        )
    print("-" * 155)
    print()

    # Banned mentions printout
    print("================================================================================")
    print("CHUNKS WITH BANNED / RESTRICTED ACTIVE INGREDIENTS")
    print("================================================================================")
    found_any_banned = False
    for chunk in all_chunks:
        if chunk["banned_mentions"]:
            found_any_banned = True
            c_crop = chunk["crop"]
            c_pages = chunk["pages"]
            c_actives = ", ".join(chunk["banned_mentions"])
            # Find the line in the chunk containing the active
            first_matching_line = ""
            for line in chunk["text"].splitlines():
                if any(BANNED_PATTERNS[act].search(line) for act in chunk["banned_mentions"]):
                    first_matching_line = sanitize_ascii(line.strip())[:120]
                    break
            print(f"Crop: {c_crop:<10} Pages: {c_pages:<8} Actives: {c_actives:<24} | Line: {first_matching_line}")
    if not found_any_banned:
        print("No banned active mentions detected.")
    print()

    # Onion boundary lines
    hort_doc_check = fitz.open(str(hort_pdf_path))
    print_onion_boundary_lines(hort_doc_check)
    hort_doc_check.close()

    # Self-test using CropRetriever
    print("================================================================================")
    print("SELF-TEST: CROPRETRIEVER RETRIEVAL ACROSS 9 CROPS X 4 TOPICS")
    print("================================================================================")
    retriever = CropRetriever(kb_dir=out_dir)

    print("\n--- Detailed Top-1 Retrieval for Tomato, Potato and Wheat ---")
    for crop in ["tomato", "potato", "wheat"]:
        for topic, q in QUERIES.items():
            results = retriever.retrieve(crop, q, k=1)
            if results:
                top1 = results[0]
                preview = sanitize_ascii(top1["text"][:150].replace("\n", " "))
                print(
                    f"[{crop.upper():<7}] Topic: {topic:<10} | Score: {top1['score']:.4f} | "
                    f"Pages: {top1['pages']:<6} | Preview: {preview}..."
                )
    print()

    # 9x4 Grid of Distinct Topic Terms Hit
    print("--- 9x4 Grid: Distinct Topic Terms Hit in Top-1 Chunk ---")
    topic_cols = ["seed", "fertilizer", "disease", "storage"]
    grid_header = f"{'Crop':<12} | " + " | ".join(f"{t.capitalize():<11}" for t in topic_cols)
    print(grid_header)
    print("-" * len(grid_header))

    for crop in ordered_crops:
        row_counts = []
        for topic in topic_cols:
            q = QUERIES[topic]
            results = retriever.retrieve(crop, q, k=1)
            if results:
                top1_text = results[0]["text"]
                hits = topic_term_hits(top1_text, topic)
            else:
                hits = 0
            row_counts.append(hits)
        row_str = f"{crop:<12} | " + " | ".join(f"{c:<11d}" for c in row_counts)
        print(row_str)
    print("-" * len(grid_header))
    print()
    print("BUILD CROP KB COMPLETE.")


if __name__ == "__main__":
    main()
