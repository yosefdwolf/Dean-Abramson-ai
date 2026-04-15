"""
RAG pipeline: embed query → search Pinecone → call Claude LLM → return answer + citations.
"""

import os
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import anthropic
from prompts import SYSTEM_PROMPT, build_rag_prompt

# Module-level singletons — loaded once at startup, reused across requests
_embedding_model: SentenceTransformer | None = None
_pinecone_index = None
_anthropic_client: anthropic.Anthropic | None = None

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PINECONE_INDEX_NAME = "abramson-lectures"
TOP_K = 5
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 1024


def _get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def _get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is None:
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        _pinecone_index = pc.Index(PINECONE_INDEX_NAME)
    return _pinecone_index


def _get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _anthropic_client


def embed_query(question: str) -> list[float]:
    """Embeds the question using the same model used at ingestion."""
    model = _get_embedding_model()
    vector = model.encode(question, normalize_embeddings=True)
    return vector.tolist()


def search_chunks(query_vector: list[float], top_k: int = TOP_K) -> list[dict]:
    """Queries Pinecone and returns the top_k most relevant chunks with metadata."""
    index = _get_pinecone_index()
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )
    chunks = []
    for match in results.matches:
        meta = match.metadata
        chunks.append({
            "video_id": meta.get("video_id", ""),
            "title": meta.get("title", ""),
            "chunk_text": meta.get("chunk_text", ""),
            "start_seconds": meta.get("start_seconds", 0),
            "timestamp_label": meta.get("timestamp_label", ""),
            "youtube_url": meta.get("youtube_url", ""),
            "published_at": meta.get("published_at", ""),
            "score": match.score,
        })
    return chunks


def call_claude(question: str, chunks: list[dict]) -> str:
    """Sends the question + context to Claude and returns the answer text."""
    client = _get_anthropic_client()
    user_message = build_rag_prompt(question, chunks)

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_message},
        ],
    )
    return response.content[0].text


def deduplicate_sources(chunks: list[dict]) -> list[dict]:
    """
    Deduplicates sources by video_id, keeping the highest-scored chunk per video.
    Returns sources formatted for the API response.
    """
    seen = {}
    for chunk in chunks:
        vid = chunk["video_id"]
        if vid not in seen or chunk["score"] > seen[vid]["score"]:
            seen[vid] = chunk

    return [
        {
            "title": c["title"],
            "timestamp": c["timestamp_label"],
            "url": c["youtube_url"],
        }
        for c in seen.values()
    ]


def answer_question(question: str) -> dict:
    """
    Full RAG pipeline.

    Args:
        question: The student's question (already validated).

    Returns:
        {"answer": str, "sources": [{"title", "timestamp", "url"}, ...]}
    """
    query_vector = embed_query(question)
    chunks = search_chunks(query_vector)

    if not chunks:
        return {
            "answer": (
                "I wasn't able to find relevant excerpts from Prof. Abramson's lectures "
                "to answer your question. Please browse his channel directly at "
                "https://www.youtube.com/@ProfessorAbramson"
            ),
            "sources": [],
        }

    answer = call_claude(question, chunks)
    sources = deduplicate_sources(chunks)

    return {"answer": answer, "sources": sources}
