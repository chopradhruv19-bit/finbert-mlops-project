"""
Load testing for the Sentiment Analysis API.
"""

import random

from locust import HttpUser, task, between


SAMPLE_HEADLINES = [
    "The company reported record profits and raised its dividend.",
    "The firm filed for bankruptcy after massive losses.",
    "Stocks closed flat on Friday amid low trading volume.",
    "Federal Reserve signals interest rate cuts later this year.",
    "Tech giant announces major layoffs amid revenue decline.",
    "Merger talks between the two firms collapsed overnight.",
    "Quarterly earnings beat analyst expectations by wide margin.",
    "Oil prices surge on supply concerns from the Middle East.",
]


class SentimentAPIUser(HttpUser):

    host = "http://127.0.0.1:8000"

    wait_time = between(1, 3)

    @task(3)
    def predict_single(self):

        headline = random.choice(SAMPLE_HEADLINES)

        self.client.post(
            "/predict",
            json={"text": headline}
        )

    @task(1)
    def predict_batch(self):

        headlines = random.sample(
            SAMPLE_HEADLINES,
            4
        )

        self.client.post(
            "/predict/batch",
            json={"texts": headlines}
        )

    @task(1)
    def health_check(self):

        self.client.get("/health")