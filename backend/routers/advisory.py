"""
Advisory router for the KRISHI-INTELLIGENCE backend.
Provides crop-routed agricultural advisory using RAG and Gemini.
"""
from __future__ import annotations

import logging
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from models.rag.advisory_engine import answer, LANGUAGES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/advisory", tags=["advisory"])


class AdvisoryChatRequest(BaseModel):
    question: Optional[str] = Field(None, max_length=500, description="Farmer's query")
    crop: Optional[str] = Field(None, description="Crop name (e.g. tomato, rice)")
    disease_class: Optional[str] = Field(None, description="PlantVillage disease class name")
    language: Optional[str] = Field("en", description="ISO 639-1 language code (default 'en')")


class SourceItem(BaseModel):
    label: str
    source: str
    pages: str
    score: float


class AdvisoryChatResponse(BaseModel):
    answer: str
    language: str
    crop: Optional[str] = None
    topic: str
    refused: bool
    refusal_reason: Optional[str] = None
    sources: List[SourceItem]
    blocked_lines_removed: int
    model_used: Optional[str] = None
    disclaimer: str
    cached: bool = False
    specific_guidance: Optional[bool] = None
    removed_lines: List[Dict[str, Any]] = Field(default_factory=list)
    translation_verified: bool = True
    translation_method: Optional[str] = None
    dose_guard_removed_lines: int = 0
    translation_retries: int = 0
    translation_missing_numbers: List[str] = Field(default_factory=list)
    translation_native_digits: int = 0
    translation_script_ok: bool = True


@router.post("/chat", response_model=AdvisoryChatResponse)
def advisory_chat(req: AdvisoryChatRequest):
    # Validate language
    lang = req.language or "en"
    if lang not in LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown language '{lang}'. Supported languages: {sorted(list(LANGUAGES.keys()))}",
        )

    # Validate non-empty question if disease_class is not provided
    q_str = (req.question or "").strip()
    if not q_str and not req.disease_class:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be empty.",
        )

    try:
        result = answer(
            question=req.question,
            crop=req.crop,
            disease_class=req.disease_class,
            language=lang,
        )
        return result
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as e:
        # Never leak API key or raw Gemini error to the client
        logger.error(f"Advisory service error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Advisory service temporarily unavailable. Please try again later.",
        )
