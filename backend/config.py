import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # project root

# CNN
CNN_CHECKPOINT_PATH = BASE_DIR / "models" / "cnn" / "checkpoints" / "best_model.pth"
CNN_INPUT_SIZE = 224

# RAG
FAISS_INDEX_PATH = BASE_DIR / "data" / "processed" / "rag" / "faiss_index" / "index.faiss"
CHUNKS_JSON_PATH = BASE_DIR / "data" / "processed" / "rag" / "chunks.json"

# Price
PRICE_MODEL_DIR  = BASE_DIR / "models" / "price"
PRICE_SCALER_DIR = BASE_DIR / "data" / "processed" / "price" / "scalers"
PRICE_DATA_PATH  = BASE_DIR / "data" / "processed" / "price" / "featured_price_data.csv"

# Server
API_HOST  = os.getenv("API_HOST", "0.0.0.0")
API_PORT  = int(os.getenv("API_PORT", 8000))
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
