import os
import json
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
import google.generativeai as genai
from rag_pipeline import store

router = APIRouter()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

INSIGHTS_PROMPT = """
Analyze the podcast transcript and return ONLY a valid JSON object (no markdown, no extra text) like this:

{
  "key_takeaways": ["takeaway 1", "takeaway 2", "takeaway 3", "takeaway 4"],
  "business_ideas": ["idea 1", "idea 2", "idea 3"],
  "action_steps": ["step 1", "step 2", "step 3", "step 4"]
}

Rules:
- key_takeaways: 4 concrete lessons from the episode
- business_ideas: 3 specific actionable business opportunities
- action_steps: 4 things a listener can do this week
- Each item must be a full sentence
- Return ONLY the JSON, nothing else
"""


class InsightsRequest(BaseModel):
    episode_id: str | None = None
    regenerate: bool = False


def _generate(transcript_context: str) -> dict:
    model = genai.GenerativeModel("gemini-pro")
    full_prompt = f"TRANSCRIPT:\n{transcript_context}\n\n{INSIGHTS_PROMPT}"
    response = model.generate_content(full_prompt)
    raw = response.text.strip()
    # Strip markdown code fences if present
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


@router.get("/insights")
async def get_insights(episode_id: str = Query(None)):
    if store.index is None:
        raise HTTPException(
            status_code=400,
            detail="No transcript indexed. POST /api/transcribe first.",
        )
    transcript_context = "\n\n".join(store.chunks)
    try:
        insights = _generate(transcript_context)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Gemini returned invalid JSON.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Insights generation failed: {e}")
    return insights


@router.post("/insights")
async def post_insights(req: InsightsRequest):
    return await get_insights(episode_id=req.episode_id)