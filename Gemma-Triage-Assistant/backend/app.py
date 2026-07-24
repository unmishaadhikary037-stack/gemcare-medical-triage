from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests

app = FastAPI()

# Allow frontend to connect with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Symptom(BaseModel):
    message: str


@app.get("/")
def home():
    return {
        "message": "Gemma Backend Running"
    }


@app.post("/chat")
def chat(data: Symptom):

    prompt = f"""
You are an AI medical triage assistant.

User symptoms:
{data.message}

Your tasks:
1. Ask relevant follow-up questions.
2. Classify urgency level:
   - Low
   - Medium
   - High
3. Give safe general guidance.
4. Do not provide a final medical diagnosis.
5. Use simple language.

Remember: You are only assisting with guidance, not replacing a doctor.
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma4:12b",
            "prompt": prompt,
            "stream": False
        }
    )

    result = response.json()

    return {
        "reply": result["response"]
    }