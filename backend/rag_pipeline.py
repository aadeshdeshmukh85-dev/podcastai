import os
import json
import faiss
import numpy as np
from typing import List, Tuple
import google.generativeai as genai

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 4
EMBED_MODEL = "models/text-embedding-004"


def chunk_transcript(text: str) -> List[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def embed_texts(texts: List[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=text,
            task_type="retrieval_document"
        )
        vectors.append(result["embedding"])
    return np.array(vectors, dtype="float32")


def embed_query(query: str) -> np.ndarray:
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=query,
        task_type="retrieval_query"
    )
    return np.array([result["embedding"]], dtype="float32")


class FAISSStore:
    def __init__(self):
        self.index = None
        self.chunks: List[str] = []
        self.episode_id = None

    def build(self, episode_id: str, chunks: List[str]) -> None:
        self.chunks = chunks
        self.episode_id = episode_id
        vectors = embed_texts(chunks)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("FAISS index not built. Call build() first.")
        q_vec = embed_query(query)
        faiss.normalize_L2(q_vec)
        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str) -> None:
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}.json", "w") as f:
            json.dump({"episode_id": self.episode_id, "chunks": self.chunks}, f)

    def load(self, path: str) -> None:
        self.index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.json") as f:
            data = json.load(f)
        self.episode_id = data["episode_id"]
        self.chunks = data["chunks"]


store = FAISSStore()


def ingest_transcript(episode_id: str, transcript: str) -> int:
    chunks = chunk_transcript(transcript)
    store.build(episode_id, chunks)
    return len(chunks)


def retrieve_context(query: str, top_k: int = TOP_K) -> str:
    results = store.retrieve(query, top_k)
    return "\n\n---\n\n".join(chunk for chunk, _ in results)