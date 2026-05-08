from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes import transcribe, chat, insights
from dotenv import load_dotenv
from routes import transcribe, chat, insights, chatdirect 

load_dotenv()

app = FastAPI(
    title="PodcastAI API",
    description="AI-powered podcast interaction platform backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(transcribe.router, prefix="/api", tags=["transcribe"])
app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(insights.router, prefix="/api", tags=["insights"])
app.include_router(chatdirect.router, prefix="/api", tags=["chatdirect"])
app.include_router(chatdirect.router, prefix="/api", tags=["chat-direct"])
@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}