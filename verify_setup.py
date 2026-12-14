import sys
print(f"Python version: {sys.version}")

import numpy as np
print(f"NumPy: {np.__version__}")

import pandas as pd
print(f"Pandas: {pd.__version__}")

import cv2
print(f"OpenCV: {cv2.__version__}")

import albumentations as A
print(f"Albumentations: {A.__version__}")

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available locally: {torch.cuda.is_available()}")

import timm
print(f"timm: {timm.__version__}")

import sklearn
print(f"Scikit-learn: {sklearn.__version__}")

import langchain
print(f"LangChain: {langchain.__version__}")

import faiss
print(f"FAISS: {faiss.__version__}")

import sentence_transformers
print(f"Sentence Transformers: {sentence_transformers.__version__}")

import fastapi
print(f"FastAPI: {fastapi.__version__}")

import uvicorn
print(f"Uvicorn: {uvicorn.__version__}")

import pymupdf
print(f"PyMuPDF: {pymupdf.__version__}")

import transformers
print(f"Transformers: {transformers.__version__}")

import mlflow
print(f"MLflow: {mlflow.__version__}")

print("\nAll libraries imported successfully.")
print("Local environment is ready.")
