"""
AI-Powered Telemedicine Triage Assistant - Backend
---------------------------------------------------
FastAPI backend that takes basic patient-reported symptom info and returns
a NON-DIAGNOSTIC triage suggestion using a local Gemma model served by Ollama.

Run with:
    uvicorn app:app --reload --port 8000

Requires Ollama running locally with the model pulled, e.g.:
    ollama pull gemma4:12b
    ollama serve
"""

import json
import re
import logging

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma4:12b"
OLLAMA_TIMEOUT_SECONDS = 30

DISCLAIMER = (
    "This tool is for informational purposes only and is not a substitute "
    "for professional medical advice."
)

VALID_URGENCY_LEVELS = {"SELF_CARE", "CONSULT_DOCTOR", "EMERGENCY"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("triage-backend")

# --------------------------------------------------------------------------
# FastAPI app + CORS
# --------------------------------------------------------------------------

app = FastAPI(title="Telemedicine Triage Assistant API")

# For a hackathon it's simplest to allow all origins. If you want to lock
# this down later, replace "*" with your frontend's actual origin, e.g.
# "http://127.0.0.1:5500".
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Request / Response models
# --------------------------------------------------------------------------

class SymptomRequest(BaseModel):
    age: int = Field(..., ge=0, le=120)
    gender: str
    symptoms: str
    duration: str
    pain_level: int = Field(..., ge=0, le=10)


class TriageResponse(BaseModel):
    urgency: str
    explanation: str
    recommendation: str
    disclaimer: str = DISCLAIMER


# --------------------------------------------------------------------------
# Emergency keyword guardrail
# --------------------------------------------------------------------------
# This is a deterministic safety net that runs BEFORE we even ask the model
# anything. If the patient's described symptoms match any of these red-flag
# patterns, we immediately return EMERGENCY. We never rely on the LLM alone
# to catch these, since LLM output can be inconsistent.

EMERGENCY_PATTERNS = [
    r"chest\s*pain",
    r"chest\s*pressure",
    r"chest\s*tightness",
    r"can'?t\s*breathe",
    r"cannot\s*breathe",
    r"difficulty\s*breathing",
    r"trouble\s*breathing",
    r"shortness\s*of\s*breath",
    r"gasping",
    r"blue\s*lips",
    r"lips?\s*turning\s*blue",
    r"face\s*droop",
    r"facial\s*droop",
    r"one\s*side\s*of\s*(the\s*)?face",
    r"arm\s*weakness",
    r"sudden\s*weakness",
    r"slurred\s*speech",
    r"can'?t\s*speak\s*properly",
    r"stroke",
    r"unconscious",
    r"unresponsive",
    r"passed\s*out",
    r"loss\s*of\s*consciousness",
    r"fainted\s*and\s*(won'?t|will\s*not)\s*wake",
    r"uncontrolled\s*bleeding",
    r"bleeding\s*(that\s*)?(won'?t|will\s*not)\s*stop",
    r"heavy\s*bleeding",
    r"severe\s*bleeding",
    r"thunderclap\s*headache",
    r"worst\s*headache\s*of\s*(my|his|her|their)\s*life",
    r"sudden\s*(severe|extreme)\s*headache",
    r"seizure",
    r"convulsion",
]

EMERGENCY_REGEX = re.compile("|".join(EMERGENCY_PATTERNS), re.IGNORECASE)


def check_emergency_keywords(symptoms: str) -> bool:
    """Return True if the symptom text matches any known emergency red flag."""
    return bool(EMERGENCY_REGEX.search(symptoms or ""))


# --------------------------------------------------------------------------
# Prompting Gemma via Ollama
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a medical TRIAGE ASSISTANT, not a doctor. Your only job is to
suggest how urgently a person should seek care, based on the symptoms they describe.

STRICT RULES (never break these):
1. You NEVER diagnose a specific disease or condition. Do not name illnesses
   (e.g. do not say "you have the flu" or "this looks like appendicitis").
2. You NEVER recommend or name any medication, drug, dosage, or supplement.
3. You ONLY classify urgency into exactly one of these three values:
   - "SELF_CARE": mild, non-alarming symptoms that can likely be managed at home.
   - "CONSULT_DOCTOR": symptoms that should be checked by a doctor soon, but are
     not immediately life-threatening.
   - "EMERGENCY": symptoms that could be life-threatening and need immediate
     emergency care (call emergency services / go to the ER right now).
4. When in doubt between two levels, choose the MORE cautious (higher urgency) one.
5. Always be calm, clear, and non-alarmist in tone, but do not minimize real risk.
6. You must respond with ONLY a valid JSON object, with no extra text, no markdown
   fences, and no commentary outside the JSON. The JSON object must have exactly
   these keys: "urgency", "explanation", "recommendation".
   - "urgency": one of SELF_CARE, CONSULT_DOCTOR, EMERGENCY (exact text, uppercase).
   - "explanation": 1-3 short sentences explaining WHY this urgency level fits,
     in plain, non-technical language, without naming a specific disease.
   - "recommendation": 1-3 short sentences of practical next steps
     (e.g. rest and hydration, see a doctor within 24-48 hours, call emergency
     services immediately), without naming any medication.
"""


def build_user_prompt(data: SymptomRequest) -> str:
    return f"""Patient-reported information:
- Age: {data.age}
- Gender: {data.gender}
- Symptoms: {data.symptoms}
- Duration of symptoms: {data.duration}
- Self-reported pain level (0-10): {data.pain_level}

Based on the rules you were given, respond with ONLY the JSON object described above.
"""


def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """Calls the local Ollama server and returns the raw text response."""
    full_prompt = f"{system_prompt}\n\n{user_prompt}"

    payload = {
        "model": MODEL_NAME,
        "prompt": full_prompt,
        "stream": False,
        # Ask Ollama to constrain output to valid JSON where the model supports it.
        "format": "json",
        "options": {
            "temperature": 0.2,
        },
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


def extract_json_object(raw_text: str) -> dict:
    """
    Tries to parse the model's raw text as JSON. Falls back to extracting the
    first {...} block if the model added stray text or markdown fences.
    """
    raw_text = raw_text.strip()

    # Try direct parse first.
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Last resort: grab the first { ... } block in the text.
    brace_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("Could not parse a JSON object from the model's response.")


def safe_fallback_response(reason: str) -> TriageResponse:
    """
    A safe, conservative response used whenever something goes wrong
    (Ollama down, bad/unparseable output, etc). We default to CONSULT_DOCTOR
    rather than SELF_CARE, since that is the safer failure mode.
    """
    logger.warning("Falling back to safe default response: %s", reason)
    return TriageResponse(
        urgency="CONSULT_DOCTOR",
        explanation=(
            "We couldn't reliably analyze your symptoms automatically right now, "
            "so we're erring on the side of caution."
        ),
        recommendation=(
            "Please consult a doctor or licensed healthcare provider to review "
            "your symptoms. If symptoms are severe or worsening, seek care sooner."
        ),
        disclaimer=DISCLAIMER,
    )


def emergency_response(matched: bool) -> TriageResponse:
    return TriageResponse(
        urgency="EMERGENCY",
        explanation=(
            "The symptoms you described include one or more warning signs that "
            "can indicate a serious, potentially life-threatening condition."
        ),
        recommendation=(
            "Call your local emergency number or go to the nearest emergency "
            "room immediately. Do not wait or try to self-treat."
        ),
        disclaimer=DISCLAIMER,
    )


# --------------------------------------------------------------------------
# Route
# --------------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/analyze", response_model=TriageResponse)
def analyze_symptoms(data: SymptomRequest):
    # 1. Deterministic emergency guardrail runs FIRST, regardless of the model.
    if check_emergency_keywords(data.symptoms):
        return emergency_response(matched=True)

    # 2. Ask the model for a triage suggestion.
    user_prompt = build_user_prompt(data)

    try:
        raw_output = call_ollama(SYSTEM_PROMPT, user_prompt)
    except requests.exceptions.ConnectionError:
        return safe_fallback_response("Could not connect to Ollama. Is it running?")
    except requests.exceptions.Timeout:
        return safe_fallback_response("Ollama request timed out.")
    except requests.exceptions.RequestException as exc:
        return safe_fallback_response(f"Ollama request failed: {exc}")

    # 3. Parse the model's output into structured JSON.
    try:
        parsed = extract_json_object(raw_output)
    except ValueError as exc:
        return safe_fallback_response(f"Could not parse model output: {exc}")

    urgency = str(parsed.get("urgency", "")).strip().upper()
    explanation = str(parsed.get("explanation", "")).strip()
    recommendation = str(parsed.get("recommendation", "")).strip()

    # 4. Validate the urgency value the model gave us.
    if urgency not in VALID_URGENCY_LEVELS:
        return safe_fallback_response(f"Model returned invalid urgency value: {urgency!r}")

    if not explanation or not recommendation:
        return safe_fallback_response("Model response was missing explanation or recommendation.")

    # 5. Final safety net: re-check keywords against the model's own decision.
    #    If the model somehow said something less urgent than SELF_CARE/CONSULT_DOCTOR
    #    but red-flag keywords are present, this was already caught in step 1,
    #    so this is just an extra layer of defense in case of future changes.
    if check_emergency_keywords(data.symptoms) and urgency != "EMERGENCY":
        return emergency_response(matched=True)

    return TriageResponse(
        urgency=urgency,
        explanation=explanation,
        recommendation=recommendation,
        disclaimer=DISCLAIMER,
    )