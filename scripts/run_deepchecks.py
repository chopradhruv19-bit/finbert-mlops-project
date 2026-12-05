"""
Model quality check using Deepchecks.

Run:
    python scripts/run_deepchecks.py
"""

import os
import sys
import math

import pandas as pd
import yaml
from dotenv import load_dotenv
from deepchecks.nlp import TextData
from deepchecks.nlp.checks import PropertyDrift, PredictionDrift

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from app.utils import load_classifier  # noqa: E402

load_dotenv()


def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)["deepchecks"]


def run_predictions(classifier, texts):
    results = classifier(
        texts,
        batch_size=32,
        truncation=True,
        max_length=512
    )
    return [r["label"] for r in results]


def main():
    params = load_params()

    property_threshold = params[
        "property_drift_threshold"
    ]

    prediction_threshold = params[
        "prediction_drift_threshold"
    ]

    print("Loading sentiment model...")
    classifier = load_classifier()

    stream_df = pd.read_csv("data/stream.csv")
    test_df = pd.read_csv("data/test.csv")

    stream_texts = stream_df["text"].tolist()
    test_texts = test_df["text"].tolist()

    print("Creating TextData objects...")

    test_dataset = TextData(
        raw_text=test_texts,
        task_type="text_classification"
    )

    stream_dataset = TextData(
        raw_text=stream_texts,
        task_type="text_classification"
    )

    print("Calculating NLP properties...")

    test_dataset.calculate_builtin_properties(
        include_properties=["Sentiment"]
    )

    stream_dataset.calculate_builtin_properties(
        include_properties=["Sentiment"]
    )

    print("Running NLP Property Drift...")

    property_result = PropertyDrift().run(
        train_dataset=test_dataset,
        test_dataset=stream_dataset,
        with_display=False
    )

    property_score = float(
        property_result.value["Sentiment"]["Drift score"]
    )

    print(f"Property drift: {property_score:.4f}")
    print(f"Property threshold: {property_threshold}")

    if (
        not math.isfinite(property_score)
        or property_score > property_threshold
    ):
        print("FAILED: Property drift exceeds threshold.")
        sys.exit(1)

    print("PASSED: Property drift check.")

    print("Generating model predictions...")

    test_predictions = run_predictions(
        classifier, test_texts
    )

    stream_predictions = run_predictions(
        classifier, stream_texts
    )

    print("Running Prediction Drift...")

    prediction_check = PredictionDrift(
        drift_mode="prediction"
    ).add_condition_drift_score_less_than(
        prediction_threshold
    )

    prediction_result = prediction_check.run(
        train_dataset=test_dataset,
        test_dataset=stream_dataset,
        train_predictions=test_predictions,
        test_predictions=stream_predictions,
        model_classes=["negative", "neutral", "positive"],
        with_display=False
    )

    prediction_score = float(
        prediction_result.value["Drift score"]
    )

    print(f"Prediction drift: {prediction_score:.4f}")
    print(f"Prediction threshold: {prediction_threshold}")

    if (
        not math.isfinite(prediction_score)
        or prediction_score > prediction_threshold
    ):
        print("FAILED: Prediction drift exceeds threshold.")
        sys.exit(1)

    print("PASSED: Prediction drift check.")
    print("SUCCESS: All Deepchecks quality checks passed.")


if __name__ == "__main__":
    main()