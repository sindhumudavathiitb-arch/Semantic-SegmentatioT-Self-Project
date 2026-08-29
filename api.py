"""
FastAPI REST API for Semantic Segmentation Inference
"""

import os
import io
import json
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from src.predict import SegmentationInference
from src.utils import image_to_base64, CLASS_PALETTE

app = FastAPI(
    title="Semantic Segmentation API",
    description="Computer Vision REST API for real-time semantic segmentation and mask overlays.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "models/unet_segmentation.pt"
METRICS_PATH = "models/metrics.json"

inference_engine: Optional[SegmentationInference] = None


def get_inference_engine() -> SegmentationInference:
    global inference_engine
    if inference_engine is None:
        inference_engine = SegmentationInference(model_path=MODEL_PATH if os.path.exists(MODEL_PATH) else None)
    return inference_engine


@app.get("/health", tags=["Health"])
def health_check():
    engine = get_inference_engine()
    return {
        "status": "healthy",
        "model_loaded": engine is not None,
        "device": str(engine.device),
        "version": "1.0.0"
    }


@app.get("/classes", tags=["Metadata"])
def get_semantic_classes():
    return {
        "classes": [
            {"id": k, "name": v[0], "color_rgb": v[1]}
            for k, v in CLASS_PALETTE.items()
        ]
    }


@app.get("/metrics", tags=["Metadata"])
def get_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"message": "Metrics not found. Please train model first."}


@app.post("/segment", tags=["Inference"])
async def segment_image(
    file: UploadFile = File(...),
    alpha: float = Query(0.5, ge=0.0, le=1.0, description="Overlay blending transparency"),
):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {e}")

    engine = get_inference_engine()
    try:
        result = engine.predict(image, alpha=alpha)
        
        # Serialize images to base64
        color_mask_b64 = image_to_base64(result["color_mask_pil"])
        overlay_b64 = image_to_base64(result["overlay_pil"])

        return {
            "image_size": result["image_size"],
            "latency_ms": result["latency_ms"],
            "class_distribution": result["class_distribution"],
            "color_mask_base64": color_mask_b64,
            "overlay_base64": overlay_b64
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
