"""
Financial News Sentiment Prediction API.
"""

import os
import json
import time
import logging

from datetime import datetime, timezone
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from utils import load_classifier


# Structured logging

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("finbert-api")


def log(level: str, message: str, **kwargs):

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "message": message,
        **kwargs,
    }

    logger.log(
        getattr(logging, level.upper(), logging.INFO),
        json.dumps(entry)
    )


# Prometheus monitoring

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total successful predictions",
    ["sentiment"]
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_ms",
    "Prediction latency in milliseconds",
    buckets=(5, 10, 25, 50, 100, 250,
             500, 1000, 2500, 5000, 10000)
)

PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total prediction errors"
)


load_dotenv()

classifiers = {}


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


class PredictionResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):

    log("INFO", "Loading model...")

    try:
        classifiers["sentiment"] = load_classifier()

        log("INFO", "Model loaded successfully")

    except Exception as e:
        log("ERROR", "Model loading failed", error=str(e))
        raise

    try:
        yield

    finally:
        classifiers.clear()
        log("INFO", "Model unloaded")


app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    lifespan=lifespan
)


def run_predictions(
    texts: list[str]
) -> list[PredictionResult]:

    try:

        for text in texts:
            if len(text) > 2000:

                log(
                    "WARNING",
                    "Long input may be truncated",
                    text_length=len(text)
                )

        start = time.perf_counter()

        predictions = classifiers["sentiment"](
            texts,
            truncation=True,
            max_length=512
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        if len(predictions) != len(texts):
            raise RuntimeError(
                "Unexpected number of predictions"
            )

        results = []

        for text, prediction in zip(
            texts, predictions
        ):

            sentiment = str(
                prediction["label"]
            ).lower()

            confidence = float(
                prediction["score"]
            )

            result = PredictionResult(
                text=text,
                sentiment=sentiment,
                confidence=confidence,
                latency_ms=latency_ms
            )

            results.append(result)

            PREDICTION_REQUESTS.labels(
                sentiment=sentiment
            ).inc()

            PREDICTION_LATENCY.observe(
                latency_ms
            )

            log(
                "INFO",
                "Prediction completed",
                sentiment=sentiment,
                confidence=confidence,
                latency_ms=latency_ms
            )

        return results

    except Exception as e:

        PREDICTION_ERRORS.inc()

        log(
            "ERROR",
            "Prediction failed",
            error=str(e)
        )

        raise


@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )


@app.get("/health")
def health():

    if "sentiment" not in classifiers:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictionResult
)
def predict(request: PredictRequest):

    if "sentiment" not in classifiers:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not request.text.strip():

        raise HTTPException(
            status_code=422,
            detail="Text must not be empty"
        )

    return run_predictions(
        [request.text]
    )[0]


@app.post(
    "/predict/batch",
    response_model=list[PredictionResult]
)
def predict_batch(request: PredictBatchRequest):

    if "sentiment" not in classifiers:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not request.texts:

        raise HTTPException(
            status_code=422,
            detail="Texts list must not be empty"
        )

    if any(not text.strip() for text in request.texts):

        raise HTTPException(
            status_code=422,
            detail="Texts must not contain empty strings"
        )

    return run_predictions(request.texts)


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000))
    )