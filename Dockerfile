FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DOME_HOST=0.0.0.0 \
    DOME_PORT=8000 \
    DOME_DB_PATH=/app/data/observatory_dome.sqlite \
    DOME_CONFIG_DIR=/app/configs

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data && chmod 777 /app/data

EXPOSE 8000

CMD ["python3", "-m", "observatory_dome_rag.server", "--host", "0.0.0.0", "--port", "8000"]
