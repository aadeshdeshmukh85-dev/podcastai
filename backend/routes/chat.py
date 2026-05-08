import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import google.generativeai as genai

from rag_pipeline import retrieve_context

router = APIRouter()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

SYSTEM_BASE = """You are an intelligent assistant that answers questions strictly based on the podcast transcript.
Provide clear, concise, and actionable insights. If relevant, extract business ideas and practical steps.
Always base your answers ONLY on the provided context. If the context doesn't contain enough information, say so honestly."""


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    history: list[Message] = []
    episode_id: str | None = None


@router.post("/chat")
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        context = retrieve_context(req.query)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    system_prompt = f"{SYSTEM_BASE}\n\n--- TRANSCRIPT CONTEXT ---\n{context}\n--- END CONTEXT ---"

    # Build Gemini chat history
    history = []
    for msg in req.history[-6:]:
        role = "user" if msg.role == "user" else "model"
        history.append({"role": role, "parts": [msg.content]})

    try:
        model = genai.GenerativeModel(
            model_name="gemini-pro",
            system_instruction=system_prompt
        )
        chat_session = model.start_chat(history=history)
        response = chat_session.send_message(req.query)
        answer = response.text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini error: {e}")

    return {
        "answer": answer,
        "sources": context.split("\n\n---\n\n"),
    }