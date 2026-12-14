import sys
import json
import re
import argparse
import numpy as np
import faiss
import fitz
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from sentence_transformers import SentenceTransformer

def print_section(title):
    print(f"\n{'='*80}\n{title}\n{'='*80}")

def chunk_text(text, chunk_size=512, overlap=64):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        # Keep chunk if it has at least 50 words, or if it's the very first chunk and shorter than 50
        if len(chunk_words) >= 50 or (len(chunks) == 0 and len(chunk_words) > 0):
            chunks.append(" ".join(chunk_words))
        # Move forward
        i += (chunk_size - overlap)
    return chunks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force overwrite without prompting")
    args = parser.parse_args()

    input_folder = Path("data/raw/icar_pdfs")
    output_folder = Path("data/processed/rag")
    faiss_folder = output_folder / "faiss_index"
    
    output_folder.mkdir(parents=True, exist_ok=True)
    faiss_folder.mkdir(parents=True, exist_ok=True)
    
    chunks_path = output_folder / "chunks.json"
    embeddings_path = output_folder / "embeddings.npy"
    index_path = faiss_folder / "index.faiss"
    metadata_path = faiss_folder / "metadata.json"

    # Part 1 — Load and Extract Text from All PDFs
    print_section("Part 1 — Load and Extract Text from All PDFs")
    
    pdf_files = list(input_folder.glob("*.pdf"))
    print(f"Total PDF files found: {len(pdf_files)}")
    
    if len(pdf_files) == 0:
        print("Error: Zero PDFs found in input directory.")
        sys.exit(1)
        
    extracted_docs = []
    skipped_count = 0
    
    for pdf_path in pdf_files:
        doc = fitz.open(str(pdf_path))
        raw_text = ""
        for page in doc:
            raw_text += page.get_text()
        
        # Cleaning steps in exact order
        text = raw_text.replace('\t', ' ')
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = text.strip()
        
        word_count = len(text.split())
        if word_count < 200:
            print(f"WARNING: {pdf_path.name} has only {word_count} words — may be a scanned image PDF. Skipping.")
            skipped_count += 1
        else:
            print(f"EXTRACTED: {pdf_path.name} — {word_count} words across {doc.page_count} pages")
            extracted_docs.append({'filename': pdf_path.name, 'text': text})
        doc.close()
            
    print(f"\nDocuments successfully extracted: {len(extracted_docs)}")
    print(f"Documents skipped: {skipped_count}")

    # Part 2 — Chunk the Extracted Text
    print_section("Part 2 — Chunk the Extracted Text")
    
    all_chunks_data = []
    for doc in extracted_docs:
        chunks = chunk_text(doc['text'])
        doc_name = doc['filename']
        base_name = Path(doc_name).stem
        for idx, chunk_str in enumerate(chunks):
            chunk_words = len(chunk_str.split())
            chunk_dict = {
                'chunk_id': f"{base_name}_chunk_{idx}",
                'source': doc_name,
                'text': chunk_str,
                'word_count': chunk_words
            }
            all_chunks_data.append(chunk_dict)
            
    total_chunks = len(all_chunks_data)
    
    if total_chunks == 0:
        print("No chunks created. Exiting.")
        sys.exit(1)
        
    avg_chunk_size = sum(c['word_count'] for c in all_chunks_data) / total_chunks
    
    # Calculate chunks per document
    doc_chunk_counts = {}
    for c in all_chunks_data:
        doc_chunk_counts[c['source']] = doc_chunk_counts.get(c['source'], 0) + 1
        
    max_doc = max(doc_chunk_counts.items(), key=lambda x: x[1])
    min_doc = min(doc_chunk_counts.items(), key=lambda x: x[1])
    
    print(f"Total number of chunks created across all documents: {total_chunks}")
    print(f"Average chunk size in words: {avg_chunk_size:.1f}")
    print(f"Document producing the most chunks: {max_doc[0]} ({max_doc[1]} chunks)")
    print(f"Document producing the fewest chunks: {min_doc[0]} ({min_doc[1]} chunks)")
    
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks_data, f, ensure_ascii=False, indent=2)
        
    file_size_mb = chunks_path.stat().st_size / (1024 * 1024)
    print(f"Saved chunks to {chunks_path} ({file_size_mb:.2f} MB)")

    # Part 3 — Generate Embeddings for All Chunks
    print_section("Part 3 — Generate Embeddings for All Chunks")
    
    if embeddings_path.exists() and not args.force:
        resp = input(f"{embeddings_path} already exists. Regenerate? (y/n): ")
        if resp.lower() != 'y':
            print("Skipping embedding generation and reusing existing file.")
            embeddings = np.load(embeddings_path)
        else:
            args.force = True
            
    if not embeddings_path.exists() or args.force:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model loaded: all-MiniLM-L6-v2 (384-dimensional vectors)")
        
        all_texts = [c['text'] for c in all_chunks_data]
        print(f"Generating embeddings for {len(all_texts)} chunks...")
        
        embeddings = model.encode(all_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
        print(f"Embeddings array shape: {embeddings.shape}")
        
        np.save(embeddings_path, embeddings)
        emb_size_mb = embeddings_path.stat().st_size / (1024 * 1024)
        print(f"Saved embeddings to {embeddings_path} ({emb_size_mb:.2f} MB)")

    # Part 4 — Build and Save the FAISS Index
    print_section("Part 4 — Build and Save the FAISS Index")
    
    # Load just to be sure we are working with the saved array
    embeddings = np.load(embeddings_path)
    dimension = embeddings.shape[1]
    
    faiss.normalize_L2(embeddings)
    print("Embeddings normalized for cosine similarity search.")
    
    index = faiss.IndexFlatIP(dimension)
    print(f"FAISS IndexFlatIP created with dimension {dimension}")
    
    index.add(embeddings)
    print(f"Added {embeddings.shape[0]} vectors to FAISS index.")
    
    faiss.write_index(index, str(index_path))
    
    source_documents = list(set(c['source'] for c in all_chunks_data))
    metadata = {
        "total_vectors": int(embeddings.shape[0]),
        "embedding_dimension": int(dimension),
        "embedding_model": "all-MiniLM-L6-v2",
        "similarity_metric": "cosine",
        "chunk_size_words": 512,
        "overlap_words": 64,
        "source_documents": source_documents,
        "total_source_documents": len(source_documents),
        "created_at": datetime.now().isoformat()
    }
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
        
    idx_size_mb = index_path.stat().st_size / (1024 * 1024)
    meta_size_kb = metadata_path.stat().st_size / 1024
    print(f"Saved FAISS index to {index_path} ({idx_size_mb:.2f} MB)")
    print(f"Saved metadata to {metadata_path} ({meta_size_kb:.2f} KB)")

    # Part 5 — Verify the Index Works Correctly
    print_section("Part 5 — Verify the Index Works Correctly")
    
    test_index = faiss.read_index(str(index_path))
    with open(chunks_path, 'r', encoding='utf-8') as f:
        test_chunks = json.load(f)
        
    # Reload model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    queries = [
        "Which tomato seed variety is best for Maharashtra?",
        "How much fertilizer should I apply to wheat crop?",
        "How should I store onions after harvest to prevent rotting?"
    ]
    
    all_scores_good = True
    
    for query in queries:
        query_vector = model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)
        
        scores, indices = test_index.search(query_vector, k=3)
        
        print(f"\nQUERY: {query}")
        print("TOP 3 RESULTS:")
        
        query_scores_good = False
        
        for i in range(3):
            score = float(scores[0][i])
            idx = int(indices[0][i])
            chunk = test_chunks[idx]
            
            preview = chunk['text'][:100].replace('\n', ' ')
            print(f"  [{i+1}] Score: {score:.4f} | Source: {chunk['source']} | Preview: {preview}...")
            
            if score > 0.3:
                query_scores_good = True
                
        if not query_scores_good:
            all_scores_good = False
            
    if all_scores_good:
        print("\nRETRIEVAL QUALITY: GOOD — Index is returning semantically relevant results.")
        quality_status = "PASSED"
    else:
        print("\nRETRIEVAL QUALITY: WARNING — Scores are low. Check that PDFs contain sufficient agricultural content.")
        quality_status = "WARNING"

    # Part 6 — Final Completion Summary
    print_section("Part 6 — Final Completion Summary")
    
    print("RAG KNOWLEDGE BASE CONSTRUCTION COMPLETE")
    print(f"PDFs processed successfully:     {len(extracted_docs)}")
    print(f"PDFs skipped (scanned/empty):    {skipped_count}")
    print(f"Total text chunks created:       {total_chunks}")
    print(f"Embedding dimension:             {dimension}")
    print(f"FAISS index vectors:             {test_index.ntotal}")
    print(f"Index type:                      IndexFlatIP (Exact Cosine Search)")
    print("\nFiles saved:")
    print(f"  {chunks_path}")
    print(f"  {embeddings_path}")
    print(f"  {index_path}")
    print(f"  {metadata_path}")
    print(f"\nRetrieval test: [{quality_status}]")
    print("RAG knowledge base is ready for the LangChain advisory agent.")

if __name__ == "__main__":
    main()
