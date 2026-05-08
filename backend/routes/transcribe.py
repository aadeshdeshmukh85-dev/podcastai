import os
import uuid
import tempfile
from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel, HttpUrl
import google.generativeai as genai
import yt_dlp

from rag_pipeline import ingest_transcript

router = APIRouter()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


class YouTubeRequest(BaseModel):
    youtube_url: HttpUrl
    episode_id: str | None = None


def download_youtube_audio(url: str, out_path: str) -> str:
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_path,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path + ".mp3"


def transcribe_audio(audio_path: str) -> str:
    model = genai.GenerativeModel("gemini-pro")
    with open(audio_path, "rb") as f:
        audio_data = f.read()
    response = model.generate_content([
        "Please transcribe this audio file completely and accurately.",
        {"mime_type": "audio/mp3", "data": audio_data}
    ])
    return response.text


@router.post("/transcribe/youtube")
async def transcribe_youtube(req: YouTubeRequest):
    episode_id = req.episode_id or str(uuid.uuid4())
    with tempfile.TemporaryDirectory() as tmp:
        audio_base = os.path.join(tmp, "audio")
        try:
            audio_path = download_youtube_audio(str(req.youtube_url), audio_base)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"YouTube download failed: {e}")
        try:
            transcript = transcribe_audio(audio_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    chunks_indexed = ingest_transcript(episode_id, transcript)
    return {
        "episode_id": episode_id,
        "transcript": transcript,
        "chunks_indexed": chunks_indexed,
    }


@router.post("/transcribe/upload")
async def transcribe_upload(file: UploadFile = File(...), episode_id: str | None = None):
    episode_id = episode_id or str(uuid.uuid4())
    suffix = os.path.splitext(file.filename or "audio.mp3")[1] or ".mp3"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        transcript = transcribe_audio(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")
    finally:
        os.unlink(tmp_path)

    chunks_indexed = ingest_transcript(episode_id, transcript)
    return {
        "episode_id": episode_id,
        "transcript": transcript,
        "chunks_indexed": chunks_indexed,
    }