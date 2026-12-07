FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBATE_DB_PATH=/app/data/debates.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir . && mkdir -p /app/data

EXPOSE 8000

CMD ["debate", "serve", "--host", "0.0.0.0", "--port", "8000"]
