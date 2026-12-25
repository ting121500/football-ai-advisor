FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data_cache/ ./data_cache/

# Pre-train and cache the 4-model ML ensemble from bundled 3-season historical data
RUN python -c "import asyncio; from backend.data_fetcher import data_hub; from backend.predictor import FootballPredictorEngine; asyncio.run(data_hub.load_historical_data(999999)); m = FootballPredictorEngine(data_hub).train_or_load(); print('Pre-trained ML:', m)"

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
