
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
RUN pip install -r requirements.txt

COPY src ./src
COPY templates ./templates
COPY data ./data

ENV PYTHONPATH=/app/src

ENTRYPOINT ["wswf"]
