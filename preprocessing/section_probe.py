from __future__ import annotations

import re
import string
import sys
from pathlib import Path
import fitz

# Ensure models package is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.rag.crop_config import CROP_TERMS, count_crop_mentions, CROP_REGEXES

PDF_DIR = ROOT_DIR / "data" / "raw" / "icar_pdfs"
OUTPUT_TXT = ROOT_DIR / "data" / "processed" / "rag" / "section_probe.txt"

TARGET_WORDS = {
    'tomato', 'onion', 'potato', 'wheat', 'rice', 'paddy',
    'maize', 'chilli', 'chillies', 'cotton', 'sugarcane', 'groundnut'
}
STRIP_CHARS = string.digits + string.punctuation + ' \t\r\n'

RE_TOC = re.compile(r'\s+\d{1,3}$')
RE_LATIN_HEADING = re.compile(r'^\s*\d+\.\s+[A-Z][A-Za-z\-/ ]{2,40}\(\s*[A-Z][a-z]+\s+[a-z]+')

output_lines: list[str] = []


def emit(line: str = ""):
    sanitized = line.encode('ascii', 'replace').decode('ascii')
    print(sanitized)
    output_lines.append(line)


def compress_ranges(pages: list[int]) -> str:
    if not pages:
        return "None"
    pages = sorted(set(pages))
    ranges = []
    start = pages[0]
    prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            if start == prev:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{prev}")
            start = p
            prev = p
    if start == prev:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{prev}")
    return ", ".join(ranges)


def process_pdf(pdf_path: Path):
    emit("=" * 70)
    emit(f"FILE: {pdf_path.name}")
    emit("=" * 70)

    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    # A. Number of pages
    emit(f"\nA. NUMBER OF PAGES: {total_pages}\n")

    # Pre-extract all page texts
    page_texts = [doc[i].get_text() for i in range(total_pages)]

    # B. Contents pages (first 15 pages)
    emit("B. CONTENTS PAGES (FIRST 15 PAGES, LINES ENDING IN 1-3 DIGITS):")
    toc_lines = []
    for p_idx in range(min(15, total_pages)):
        p_num = p_idx + 1
        for raw_line in page_texts[p_idx].splitlines():
            clean_line = raw_line.strip()
            if RE_TOC.search(clean_line):
                toc_lines.append(f"Page {p_num:2d}: {clean_line}")
                if len(toc_lines) >= 250:
                    break
        if len(toc_lines) >= 250:
            break

    for line in toc_lines[:250]:
        emit(f"  {line}")
    if len(toc_lines) >= 250:
        emit("  [Reached cap of 250 lines]")
    elif not toc_lines:
        emit("  None found.")

    # C. Numbered crop headings
    emit("\nC. NUMBERED CROP HEADINGS (NUMBERED NAME WITH LATIN NAME IN BRACKETS):")
    c_headings = []
    c_matches_per_crop: dict[str, list[int]] = {crop: [] for crop in ['tomato', 'chilli', 'onion', 'potato']}

    for p_idx in range(total_pages):
        p_num = p_idx + 1
        for raw_line in page_texts[p_idx].splitlines():
            clean_line = raw_line.strip()
            if RE_LATIN_HEADING.search(clean_line):
                c_headings.append((p_num, clean_line))
                for crop in ['tomato', 'chilli', 'onion', 'potato']:
                    if CROP_REGEXES[crop].search(clean_line):
                        c_matches_per_crop[crop].append(p_num)

    for p_num, heading in c_headings[:200]:
        emit(f"  Page {p_num:3d}: {heading}")
    if len(c_headings) >= 200:
        emit("  [Reached cap of 200 lines]")
    elif not c_headings:
        emit("  None found.")

    # D. Crop title lines
    emit("\nD. CROP TITLE LINES (<= 35 CHARS, NO PERIOD, STARTING WITH CROP WORD):")
    d_titles = []
    d_matches_per_crop: dict[str, list[int]] = {crop: [] for crop in ['tomato', 'chilli', 'onion', 'potato']}

    for p_idx in range(total_pages):
        p_num = p_idx + 1
        for raw_line in page_texts[p_idx].splitlines():
            line_str = raw_line.strip()
            if len(line_str) <= 35 and not line_str.endswith('.'):
                cleaned = line_str.strip(STRIP_CHARS).lower()
                first_word = cleaned.split()[0] if cleaned.split() else ''
                if any(cleaned == w or first_word == w or cleaned.startswith(w + ' ') for w in TARGET_WORDS):
                    d_titles.append((p_num, line_str))
                    for crop in ['tomato', 'chilli', 'onion', 'potato']:
                        if CROP_REGEXES[crop].search(line_str):
                            d_matches_per_crop[crop].append(p_num)

    for p_num, title in d_titles[:150]:
        emit(f"  Page {p_num:3d}: {title}")
    if len(d_titles) >= 150:
        emit("  [Reached cap of 150 lines]")
    elif not d_titles:
        emit("  None found.")

    # E. Page ranges
    emit("\nE. PAGE RANGES (WHERE CROP TERMS OCCUR AT LEAST 5 TIMES ON PAGE):")
    for crop in CROP_TERMS:
        crop_pages = []
        for p_idx in range(total_pages):
            p_num = p_idx + 1
            mentions = count_crop_mentions(page_texts[p_idx]).get(crop, 0)
            if mentions >= 5:
                crop_pages.append(p_num)
        compressed = compress_ranges(crop_pages)
        emit(f"  {crop:<12}: {compressed}")

    # F. Layout samples
    emit("\nF. LAYOUT SAMPLES (FIRST PAGE FROM SECTION C OR D AND THE NEXT PAGE):")
    for crop in ['tomato', 'chilli', 'onion', 'potato']:
        emit(f"\n--- Layout Sample for: {crop.upper()} ---")
        # Prefer Section C (numbered chapter heading with Latin name) over Section D
        sample_page = None
        if c_matches_per_crop[crop]:
            sample_page = c_matches_per_crop[crop][0]
        elif d_matches_per_crop[crop]:
            sample_page = d_matches_per_crop[crop][0]

        if sample_page is None:
            emit(f"  No heading match in section C or D for '{crop}' in this file.")
            continue

        emit(f"  Found heading match on Page {sample_page}.")

        # Page p
        p_lines = [l.strip() for l in page_texts[sample_page - 1].splitlines() if l.strip()][:45]
        emit(f"  >>> Page {sample_page} (First {len(p_lines)} non-empty lines):")
        for idx, line in enumerate(p_lines, start=1):
            emit(f"    [{idx:2d}] {line}")

        # Page p+1
        if sample_page < total_pages:
            next_page = sample_page + 1
            p1_lines = [l.strip() for l in page_texts[next_page - 1].splitlines() if l.strip()][:45]
            emit(f"  >>> Page {next_page} (First {len(p1_lines)} non-empty lines):")
            for idx, line in enumerate(p1_lines, start=1):
                emit(f"    [{idx:2d}] {line}")
        else:
            emit(f"  >>> Page {sample_page} is the last page in the document.")

    emit("\n")


def main():
    pdf_files = sorted(list(PDF_DIR.glob("*.pdf")))
    if not pdf_files:
        emit(f"ERROR: No PDF files found in {PDF_DIR}")
        sys.exit(1)

    for pdf_path in pdf_files:
        process_pdf(pdf_path)

    # Write output to section_probe.txt
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")

    emit("=" * 70)
    emit(f"SECTION PROBE COMPLETE: {OUTPUT_TXT}")
    emit("=" * 70)


if __name__ == "__main__":
    main()
