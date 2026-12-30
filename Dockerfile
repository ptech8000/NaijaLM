FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src

RUN pip install --no-cache-dir -e ".[app]"

EXPOSE 8080

CMD ["uvicorn", "naijalm.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
