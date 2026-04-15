"""
FastAPI backend for the Abramson AI Companion.

Endpoints:
  POST /api/query   — ask a question, get an answer + citations
  GET  /health      — liveness check
"""

import os
import time
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag import answer_question

app = FastAPI(title="Abramson AI Companion", version="1.0.0", docs_url=None, redoc_url=None)

# ---------------------------------------------------------------------------
# CORS — restrict to the Vercel frontend domain in production
# ---------------------------------------------------------------------------
# In local dev (no ALLOWED_ORIGINS set), allow all origins so file:// pages work
_origins_env = os.getenv("ALLOWED_ORIGINS")
ALLOWED_ORIGINS = _origins_env.split(",") if _origins_env else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# Rate limiting — simple in-process IP counter (resets on restart)
# Replace with Redis-backed solution for multi-instance deployments.
# ---------------------------------------------------------------------------
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

# {ip: [(timestamp, count), ...]}
_rate_store: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(ip: str) -> None:
    """Raises 429 if the IP has exceeded the rate limit window."""
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS

    # Purge old entries
    _rate_store[ip] = [ts for ts in _rate_store[ip] if ts > window_start]

    if len(_rate_store[ip]) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait before sending another question.",
        )

    _rate_store[ip].append(now)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class Source(BaseModel):
    title: str
    timestamp: str
    url: str


class QueryResponse(BaseModel):
    success: bool
    data: dict | None
    error: dict | None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(request: Request, body: QueryRequest):
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    result = answer_question(body.question)

    return QueryResponse(
        success=True,
        data={
            "answer": result["answer"],
            "sources": result["sources"],
        },
        error=None,
    )


# ---------------------------------------------------------------------------
# Global error handler — never leak internals to the client
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    # In production, log exc with full traceback here (e.g. to Sentry)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "data": None,
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred. Please try again.",
            },
        },
    )
