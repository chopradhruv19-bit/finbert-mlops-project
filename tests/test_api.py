"""
Integration tests for the Sentiment Analysis API.
"""

import pytest
from fastapi.testclient import TestClient


VALID_SENTIMENTS = {
    "positive",
    "negative",
    "neutral"
}

REQUIRED_FIELDS = {
    "text",
    "sentiment",
    "confidence",
    "latency_ms"
}


@pytest.mark.parametrize(
    "text",
    [
        "The company reported record profits.",
        "The firm announced massive financial losses.",
        "Stocks closed unchanged on Friday.",
    ]
)
def test_predict_returns_valid_response(
    client: TestClient,
    text
):

    response = client.post(
        "/predict",
        json={"text": text}
    )

    assert response.status_code == 200

    result = response.json()

    assert REQUIRED_FIELDS.issubset(result.keys())

    assert result["text"] == text

    assert result["sentiment"] in VALID_SENTIMENTS

    assert 0 <= result["confidence"] <= 1

    assert result["latency_ms"] >= 0


def test_predict_batch(client: TestClient):

    texts = [
        "The company reported strong earnings.",
        "The company filed for bankruptcy.",
        "The market remained stable.",
    ]

    response = client.post(
        "/predict/batch",
        json={"texts": texts}
    )

    assert response.status_code == 200

    results = response.json()

    assert isinstance(results, list)

    assert len(results) == len(texts)

    for text, result in zip(texts, results):

        assert REQUIRED_FIELDS.issubset(result.keys())

        assert result["text"] == text

        assert result["sentiment"] in VALID_SENTIMENTS

        assert 0 <= result["confidence"] <= 1

        assert result["latency_ms"] >= 0


def test_predict_batch_empty_list_returns_422(
    client: TestClient
):

    response = client.post(
        "/predict/batch",
        json={"texts": []}
    )

    assert response.status_code == 422


def test_predict_empty_text_returns_422(
    client: TestClient
):

    response = client.post(
        "/predict",
        json={"text": ""}
    )

    assert response.status_code == 422


def test_health(client: TestClient):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {"status": "ok"}