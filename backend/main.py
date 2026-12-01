
import io

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from backend.inference import PlantPredictor

app = FastAPI(title="PlantVision AI API")

import os

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        os.getenv(
            "FRONTEND_URL",
            "https://plant-vision-ai-pro.vercel.app"
        ),
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

predictor = PlantPredictor()


@app.get("/")
def home():
    return {"message": "PlantVision AI Backend Working"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WebP images allowed"
        )

    data = await file.read(10 * 1024 * 1024 + 1)

    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB"
        )

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    return predictor.predict(image)
