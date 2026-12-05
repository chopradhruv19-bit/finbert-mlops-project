import os
import json

from transformers import pipeline
from huggingface_hub import hf_hub_download


def patch_model_config(model_id):

    config_path = hf_hub_download(
        repo_id=model_id,
        filename="config.json"
    )

    with open(config_path) as f:
        config = json.load(f)

    config["id2label"] = {
        "0": "negative",
        "1": "neutral",
        "2": "positive"
    }

    config["label2id"] = {
        "negative": 0,
        "neutral": 1,
        "positive": 2
    }

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


def load_classifier():

    model_source = os.getenv(
        "MODEL_SOURCE", "mlflow"
    )

    if model_source == "huggingface":

        model_id = os.getenv(
            "HF_MODEL_ID",
            "baptle/FinBERT_market_based"
        )

        patch_model_config(model_id)

        return pipeline(
            "text-classification",
            model=model_id,
            tokenizer=model_id,
            truncation=True,
            max_length=512,
            device=-1
        )

    import mlflow
    import mlflow.transformers

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI"
    ) or "http://127.0.0.1:5000"

    model_name = os.getenv(
        "MODEL_NAME"
    ) or "finbert-sentiment-classifier"

    model_alias = os.getenv(
        "MODEL_STAGE"
    ) or "production"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    return mlflow.transformers.load_model(
        f"models:/{model_name}@{model_alias}"
    )