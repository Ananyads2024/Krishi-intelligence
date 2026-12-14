import json

with open("data/processed/rag/crop_kb/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

rice_chunks = [c for c in chunks if c.get("crop") == "rice"]
for i, c in enumerate(rice_chunks):
    if "fipronil" in c["text"].lower():
        cid = c.get("chunk_id", c.get("id", i))
        print(f"Chunk {cid}, pages {c.get('pages')}:")
        for line in c["text"].splitlines():
            if "fipronil" in line.lower():
                print("  ", line[:150])
