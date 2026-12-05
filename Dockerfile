FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV MODEL_SOURCE=huggingface
ENV HF_MODEL_ID=baptle/FinBERT_market_based
ENV API_HOST=0.0.0.0
ENV API_PORT=8000

RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ ./app/

EXPOSE 8000

CMD ["python", "app/main.py"]