import os
import secrets
from pathlib import Path
from typing import Optional

import joblib
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from sms_extraction import extract_amount, extract_date, normalize_text
from title_extraction import build_title

MODEL_DIR = Path(__file__).resolve().parent / "bank_sms_dataset"

# When the API_KEY environment variable is set, every /parse request must send
# it in the X-API-Key header. Leave it unset for local development.
API_KEY = os.environ.get("API_KEY")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: Optional[str] = Security(_api_key_header)):
    if API_KEY and not (key and secrets.compare_digest(key, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


app = FastAPI(title="Bank SMS Parser")

# Loaded once when the server starts
transaction_model = joblib.load(MODEL_DIR / "transaction_model.joblib")
type_model = joblib.load(MODEL_DIR / "type_model.joblib")


class Sms(BaseModel):
    text: str
    received_at: Optional[str] = None  # e.g. "2026-09-23T11:47:08+03:00"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/parse", dependencies=[Depends(require_api_key)])
def parse(sms: Sms):
    text = normalize_text(sms.text)

    if not transaction_model.predict([text])[0]:
        return {"isTransaction": False}

    tx_date, date_source = extract_date(text, sms.received_at)
    tx_type = str(type_model.predict([text])[0])
    title = build_title(sms.text, tx_type)

    return {
        "isTransaction": True,
        "amount": extract_amount(text),
        "date": tx_date,
        "dateSource": date_source,
        "type": tx_type,
        "title": title["title"],
        "merchant": title["merchant"],
        "counterparty": title["counterparty"],
    }
