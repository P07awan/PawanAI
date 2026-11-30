"""
PawanAI web interface.

Serves a single-page UI at "/" and a JSON prediction API at "/api/predict".

Run from the project root:
    python src/app.py
or:
    uvicorn app:app --app-dir src --reload
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Importing predict loads the vectorizer and model once, at startup
from predict import DEVICE, LABELS, MODEL_PATH, predict_sentiment


ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"

MAX_TEXT_LENGTH = 2000
MAX_BATCH_SIZE = 100


app = FastAPI(
    title="PawanAI Sentiment API",
    description="Tweet sentiment classifier (Negative / Neutral / Positive)",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., max_length=MAX_BATCH_SIZE)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "model": MODEL_PATH.name,
        "labels": list(LABELS.values()),
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    result = predict_sentiment(req.text)
    if result is None:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    return {"text": req.text, **result}


@app.post("/api/predict/batch")
def predict_batch(req: BatchRequest):
    results = []
    for text in req.texts:
        result = predict_sentiment(text[:MAX_TEXT_LENGTH])
        if result is not None:
            results.append({"text": text, **result})
    return {"results": results}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    print("PawanAI web interface running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
