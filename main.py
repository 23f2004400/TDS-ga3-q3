"""
Fixed Schema Invoice Extraction API
-------------------------------------
POST /extract
Body: {"invoice_text": "..."}
Response: {
  "invoice_no": "...", "date": "YYYY-MM-DD", "vendor": "...",
  "amount": 0.0, "tax": 0.0, "currency": "..."
}

Uses AI Pipe (https://aipipe.org) as a proxy to an OpenAI-compatible
LLM, in JSON mode, to pull structured fields out of free-text invoices.
"""

import json
import os
import re

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

# ---------------------------------------------------------------
# 1. Configure the client to talk to AI Pipe instead of OpenAI directly
# ---------------------------------------------------------------
# Get your token by logging in at https://aipipe.org/login
# Then set it as an environment variable (locally, or in Vercel's
# Environment Variables settings) named AIPIPE_TOKEN.
client = OpenAI(
    api_key=os.environ["AIPIPE_TOKEN"],
    base_url="https://aipipe.org/openai/v1",
)
MODEL_NAME = "gpt-4o-mini"  # text is enough here, no vision needed

REQUIRED_KEYS = ["invoice_no", "date", "vendor", "amount", "tax", "currency"]


# ---------------------------------------------------------------
# 2. Define the request shape
# ---------------------------------------------------------------
class InvoiceText(BaseModel):
    invoice_text: str


# ---------------------------------------------------------------
# 3. Create the app and enable CORS
# ---------------------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------
# 4. The actual endpoint
# ---------------------------------------------------------------
@app.post("/extract")
def extract(payload: InvoiceText):
    raw_fields = ask_llm_for_fields(payload.invoice_text)
    cleaned = clean_fields(raw_fields)
    return cleaned


def ask_llm_for_fields(invoice_text: str) -> dict:
    """Ask the LLM to pull out the 6 fields as strict JSON."""
    system_prompt = (
        "You extract structured data from raw invoice text. "
        "Always respond with ONLY a JSON object (no markdown, no code "
        "fences, no explanation) containing exactly these 6 keys: "
        "invoice_no, date, vendor, amount, tax, currency.\n\n"
        "Rules:\n"
        "- date must be in ISO format YYYY-MM-DD. Convert formats like "
        "'15 March 2026' to '2026-03-15'.\n"
        "- amount is the SUBTOTAL before tax (not the grand total).\n"
        "- tax is the tax amount only (e.g. GST, VAT amount in currency, "
        "not the percentage).\n"
        "- currency should be a 3-letter code (e.g. INR, USD, EUR). "
        "Infer it from symbols like 'Rs.' -> INR, '$' -> USD, '€' -> EUR.\n"
        "- amount and tax must be plain numbers (no currency symbols, "
        "no commas), e.g. 2199.00\n"
        "- If a field cannot be found in the text, use null for that key.\n"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        response_format={"type": "json_object"},  # forces valid JSON output
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": invoice_text},
        ],
    )
    content = response.choices[0].message.content
    return json.loads(content)


def clean_fields(fields: dict) -> dict:
    """
    Safety net: make sure all 6 keys are present, numbers are real
    numbers (not strings), and the date is valid ISO format. Falls
    back to null for anything broken or missing.
    """
    result = {key: fields.get(key) for key in REQUIRED_KEYS}

    # Force amount/tax to be floats or null
    for money_key in ("amount", "tax"):
        result[money_key] = to_float_or_none(result[money_key])

    # Validate date looks like YYYY-MM-DD, else null
    if result["date"] and not re.match(r"^\d{4}-\d{2}-\d{2}$", str(result["date"])):
        result["date"] = None

    # Normalize currency to uppercase 3-letter code if present
    if result["currency"]:
        result["currency"] = str(result["currency"]).strip().upper()

    return result


def to_float_or_none(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    # Strip common junk if the model returned a string like "Rs. 2,199.00"
    cleaned = re.sub(r"[^\d.]", "", str(value))
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


# ---------------------------------------------------------------
# 5. Health check root route
# ---------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "Invoice Extraction API is running"}
