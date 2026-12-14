from __future__ import annotations

import base64
import io
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from PIL import Image
import torch
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from backend.models.cnn_loader import load_model, get_device
from backend.utils.image_utils import decode_and_preprocess

router = APIRouter(prefix="/api/v1/disease", tags=["disease"])


class PredictRequest(BaseModel):
    image_b64: str           # base64-encoded JPEG/PNG


class PredictionItem(BaseModel):
    class_name:  str
    probability: float


class PredictResponse(BaseModel):
    predictions:    list[PredictionItem]
    heatmap_base64: str
    low_confidence: bool


@router.post("/predict", response_model=PredictResponse)
async def predict_disease(req: PredictRequest):
    try:
        tensor, rgb_float = decode_and_preprocess(req.image_b64)
        device = get_device()
        tensor = tensor.to(device)

        model, labels = load_model()

        # Step 1: Forward pass for top-3 predictions
        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0]

        top3_probs, top3_indices = torch.topk(probs, k=3)
        top1_idx  = int(top3_indices[0].item())
        top1_prob = float(top3_probs[0].item())

        predictions = [
            PredictionItem(
                class_name  = labels[int(idx.item())],
                probability = round(float(p.item()), 4),
            )
            for p, idx in zip(top3_probs, top3_indices)
        ]

        # Step 2: Grad-CAM overlay
        # Do not wrap the Grad-CAM call in torch.no_grad()
        cam = GradCAM(model=model, target_layers=[model.blocks[-1]])
        targets = [ClassifierOutputTarget(top1_idx)]
        grayscale_cam = cam(input_tensor=tensor, targets=targets)
        grayscale_cam_map = grayscale_cam[0, :]

        cam_overlay = show_cam_on_image(rgb_float, grayscale_cam_map, use_rgb=True)

        cam_pil = Image.fromarray(cam_overlay)
        buf = io.BytesIO()
        cam_pil.save(buf, format="PNG")
        heatmap_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        low_confidence = bool(top1_prob < 0.60)

        return PredictResponse(
            predictions    = predictions,
            heatmap_base64 = heatmap_base64,
            low_confidence = low_confidence,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
