from __future__ import annotations

import os
import tempfile
# Prevent Matplotlib cache warnings and delays on Windows
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers import disease, price, advisory
from backend.config import API_HOST, API_PORT, LOG_LEVEL, CHUNKS_JSON_PATH
from backend.models.cnn_loader import (
    load_model,
    is_model_loaded,
    get_checkpoint_val_acc,
    get_num_classes,
)
from backend.models.lstm_loader import (
    load_price_models,
    get_price_models_count,
    is_price_loaded,
)

app = FastAPI(
    title       = "Krishi Intelligence API",
    description = "CNN disease prediction · RAG advisory · Price forecast",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",
    ],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

app.include_router(disease.router)
app.include_router(price.router)
app.include_router(advisory.router)


@app.on_event("startup")
def startup_event():
    # Attempt to load CNN model at startup; log clear exception if missing/invalid
    try:
        load_model()
    except Exception as e:
        print(f"[STARTUP ERROR CNN] {type(e).__name__}: {e}")

    # Attempt to load Price models at startup; log clear exception if missing/invalid
    try:
        load_price_models()
    except Exception as e:
        print(f"[STARTUP ERROR LSTM] {type(e).__name__}: {e}")

    # Attempt to load CropRetriever at startup for RAG advisory
    try:
        from models.rag.advisory_engine import get_retriever
        get_retriever()
    except Exception as e:
        print(f"[STARTUP ERROR ADVISORY] {type(e).__name__}: {e}")


@app.get("/health")
def health():
    cnn_loaded = is_model_loaded()
    val_acc = get_checkpoint_val_acc() if cnn_loaded else None
    num_classes = get_num_classes() if cnn_loaded else None
    price_models_count = get_price_models_count()

    chunk_count = 0
    chunks_path = Path(CHUNKS_JSON_PATH)
    if chunks_path.is_file():
        try:
            with open(chunks_path, encoding="utf-8") as f:
                chunks = json.load(f)
            chunk_count = len(chunks)
        except Exception:
            chunk_count = 0

    # Advisory health metrics
    kb_chunks_path = Path("data/processed/rag/crop_kb/chunks.json")
    kb_chunk_count = 0
    if kb_chunks_path.is_file():
        try:
            with open(kb_chunks_path, encoding="utf-8") as f:
                kb_chunk_count = len(json.load(f))
        except Exception:
            kb_chunk_count = 0

    from models.rag.advisory_engine import is_gemini_configured, get_retriever
    advisory_ready = False
    try:
        retriever = get_retriever()
        advisory_ready = (retriever is not None) and (kb_chunk_count > 0)
    except Exception:
        advisory_ready = False

    gemini_configured = is_gemini_configured()
    all_ok = cnn_loaded and (price_models_count == 9) and advisory_ready and gemini_configured

    return {
        "status":                 "ok" if all_ok else "degraded",
        "service":                "krishi-intelligence-api",
        "cnn_loaded":             cnn_loaded,
        "cnn_checkpoint_val_acc": val_acc,
        "number_of_classes":      num_classes,
        "number_of_chunks":       chunk_count,
        "price_models_loaded":    price_models_count,
        "advisory_ready":         advisory_ready,
        "kb_chunks":              kb_chunk_count,
        "gemini_configured":      gemini_configured,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT,
                log_level=LOG_LEVEL, reload=True)
