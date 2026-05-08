import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

router = APIRouter()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print(f"🔑 GOOGLE_API_KEY loaded: {'YES ✅' if GOOGLE_API_KEY else 'NO ❌'}")

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

SYSTEM_PROMPT = """You are an intelligent podcast assistant for Raj Shamani's Figuring Out podcast.
Answer questions about the podcast episode and guest. Be concise, helpful, and actionable.
Share insights about business, entrepreneurship, investing, and personal growth.
Keep responses under 250 words unless asked for more detail."""


class DirectChatRequest(BaseModel):
    query: str
    episode_title: str = ""
    episode_guest: str = ""
    history: list[dict] = []


@router.post("/chat-direct")
async def chat_direct(req: DirectChatRequest):
    print(f"📩 Received query: {req.query}")
    print(f"📺 Episode: {req.episode_title} — {req.episode_guest}")

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY not found in .env file"
        )

    system = f"""{SYSTEM_PROMPT}

CURRENT EPISODE: "{req.episode_title}" featuring {req.episode_guest} on Raj Shamani's Figuring Out podcast."""

    try:
        # Simple approach — no history, just direct generation
        # This avoids all history format issues
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=system
        )

        # Build full prompt with history as text context
        full_prompt = req.query
        if req.history:
            context_lines = []
            for msg in req.history[-4:]:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if content.strip() and role in ("user", "assistant"):
                    label = "User" if role == "user" else "Assistant"
                    context_lines.append(f"{label}: {content}")
            if context_lines:
                full_prompt = (
                    "Previous conversation:\n"
                    + "\n".join(context_lines)
                    + f"\n\nCurrent question: {req.query}"
                )

        print(f"🚀 Sending to Gemini: {full_prompt[:100]}...")
        response = model.generate_content(full_prompt)
        answer = response.text
        print(f"✅ Gemini responded: {answer[:80]}...")
        return {"answer": answer}

    except Exception as e:
        print(f"❌ Gemini error details: {type(e).__name__}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Gemini error: {type(e).__name__}: {str(e)}"
        )