"""
Production monitoring stream for FinBERT sentiment API.
"""

import os
import time

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_HOST = os.getenv("API_HOST", "localhost")

if API_HOST == "0.0.0.0":
    API_HOST = "127.0.0.1"

API_PORT = os.getenv("API_PORT", "8000")
API_URL = f"http://{API_HOST}:{API_PORT}"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI"
) or "http://127.0.0.1:5000"

MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "finbert-financial-sentiment"
)

WINDOW_SIZE = 50
SLEEP_MS = 100


def predict(text: str) -> dict:

    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        timeout=10
    )

    response.raise_for_status()

    return response.json()


def log_window(window: list[dict], window_idx: int) -> None:

    if not window:
        return

    total = len(window)

    positive = sum(
        r["sentiment"].lower() == "positive"
        for r in window
    )

    negative = sum(
        r["sentiment"].lower() == "negative"
        for r in window
    )

    neutral = sum(
        r["sentiment"].lower() == "neutral"
        for r in window
    )

    metrics = {
        "pct_positive": positive / total * 100,
        "pct_negative": negative / total * 100,
        "pct_neutral": neutral / total * 100,
        "avg_confidence": sum(
            r["confidence"] for r in window
        ) / total,
        "avg_latency_ms": sum(
            r["latency_ms"] for r in window
        ) / total
    }

    mlflow.log_metrics(
        metrics,
        step=window_idx
    )

    print(f"\nWindow {window_idx} completed")
    print(f"Predictions: {total}")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


def main():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    data = pd.read_csv("data/stream.csv")
    headlines = data["text"].dropna().tolist()

    print("Starting production monitoring...")
    print(f"Total headlines: {len(headlines)}")
    print(f"API URL: {API_URL}")

    health = requests.get(
        f"{API_URL}/health",
        timeout=10
    )

    health.raise_for_status()

    window = []
    window_idx = 0

    with mlflow.start_run(
        run_name="production-monitoring"
    ):

        mlflow.log_params({
            "window_size": WINDOW_SIZE,
            "sleep_ms": SLEEP_MS,
            "total_headlines": len(headlines)
        })

        for headline in headlines:

            result = predict(str(headline))

            window.append(result)

            if len(window) >= WINDOW_SIZE:

                window_idx += 1
                log_window(window, window_idx)
                window = []

            time.sleep(SLEEP_MS / 1000)

        if window:

            window_idx += 1
            log_window(window, window_idx)

    print("\nSUCCESS: Production monitoring completed.")
    print(f"Total observation windows: {window_idx}")


if __name__ == "__main__":
    main()