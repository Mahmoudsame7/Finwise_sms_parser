---
title: Finwise SMS Parser
emoji: 💬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Finwise SMS Parser

FastAPI service that detects bank SMS transactions and extracts amount, date,
type, title, merchant and transfer counterparty.

## Endpoints

- `GET /health` – liveness check
- `POST /parse` – body `{"text": "...", "received_at": "2026-09-23T11:47:08+03:00"}`
- `GET /docs` – interactive API docs

When the `API_KEY` environment variable (or Space secret) is set, `/parse`
requires the header `X-API-Key: <key>`.

## Run locally

```bash
.venv/bin/uvicorn sms_parser_api:app --reload --port 8000
```

## Retrain the models

```bash
pip install -r requirements-train.txt
python script.py
```

## Deploy

Every push to `main` is uploaded to the Hugging Face Space by
`.github/workflows/deploy-hf-space.yml` (needs the `HF_TOKEN` repository
secret and the `HF_SPACE` repository variable, e.g. `username/finwise-sms-parser`).
