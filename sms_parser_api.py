from typing import Optional

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from sms_extraction import extract_amount, extract_date, normalize_text
from title_extraction import build_title

app = FastAPI()

# Loaded once when the server starts
transaction_model = joblib.load("./bank_sms_dataset/transaction_model.joblib")
type_model = joblib.load("./bank_sms_dataset/type_model.joblib")


class Sms(BaseModel):
    text: str
    received_at: Optional[str] = None  # e.g. "2026-09-23T11:47:08+03:00"


@app.post("/parse")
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
