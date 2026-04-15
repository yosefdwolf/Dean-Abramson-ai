# Abramson AI Companion

An AI chatbot that lets students ask questions and get answers grounded in
Prof. Henry Abramson's YouTube lectures — with citations linking to the exact
video and timestamp.

---

## Architecture

```
Question → Embed (sentence-transformers) → Pinecone semantic search
        → Top-5 relevant transcript chunks → Claude claude-haiku-4-5
        → Answer + source citations (title, timestamp, YouTube link)
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo>
cd abramson-ai
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

Required keys:
- `YOUTUBE_API_KEY` — [Google Cloud Console](https://console.cloud.google.com) → Enable YouTube Data API v3
- `PINECONE_API_KEY` — [app.pinecone.io](https://app.pinecone.io)
- `ANTHROPIC_API_KEY` — [console.anthropic.com](https://console.anthropic.com)

---

## Running the Ingestion Pipeline

Run these three scripts **once** to populate the vector database.
Re-run `chunk_embed_store.py` whenever new videos are published.

```bash
cd ingestion

# Step 1: Fetch all video metadata from YouTube
python fetch_videos.py
# → Creates data/videos.json

# Step 2: Download transcripts for all videos
python fetch_transcripts.py
# → Creates data/transcripts/{video_id}.json for each video with a transcript

# Step 3: Chunk, embed, and store in Pinecone
python chunk_embed_store.py
# → Upserts all chunks into Pinecone (~10–30 min for 150+ videos)
```

---

## Running the API Locally

```bash
cd api
uvicorn main:app --reload --port 8000
```

Open `frontend/index.html` in a browser, or run a local static server:

```bash
cd frontend
python -m http.server 3000
# Then visit http://localhost:3000
```

Update `.env`: `ALLOWED_ORIGINS=http://localhost:3000`

---

## Deploying to Vercel

```bash
npm i -g vercel
vercel login
vercel --prod
```

Set environment variables in the Vercel dashboard:
- `PINECONE_API_KEY`
- `ANTHROPIC_API_KEY`
- `ALLOWED_ORIGINS` (your Vercel domain, e.g. `https://abramson-ai.vercel.app`)

> **Note:** The ingestion pipeline is local-only. The Vercel deployment only
> hosts the API and frontend. You do not need `YOUTUBE_API_KEY` in Vercel.

---

## Sample Test Questions

Use these to verify the RAG pipeline is working correctly:

| Question | Expected citation |
|----------|-------------------|
| What does Prof. Abramson say about the Piaseczno Rebbe? | Warsaw Ghetto lecture |
| What caused the 1919 pogroms in Ukraine? | Ukrainian-Jewish history lecture |
| How does Hasidism explain the concept of devekut? | Hasidic thought lecture |
| What was the Esh Kodesh? | Warsaw Ghetto / Piaseczno lecture |
| How did the Talmud develop after the destruction of the Temple? | Talmud survey lecture |

---

## Cost Estimate

| Item | Cost |
|------|------|
| YouTube Data API v3 | Free (10K req/day) |
| youtube-transcript-api | Free |
| sentence-transformers (local) | Free |
| Pinecone free tier (100K vectors) | Free |
| Claude claude-haiku-4-5 (~2M tokens at launch) | ~$25–35 |
| Vercel hosting | Free |
| Domain (optional) | ~$10 |
| **Total** | **~$35–45** |

---

## Security

- Claude API key lives in environment variables — never in the frontend
- Backend validates question length (max 500 chars)
- Rate limiting: 20 requests per 60 seconds per IP
- CORS restricted to the configured `ALLOWED_ORIGINS` domain only
- No user data is stored or logged

---

## Project Structure

```
abramson-ai/
├── ingestion/
│   ├── config.py              # Channel ID, paths, chunking settings
│   ├── fetch_videos.py        # Pulls video list + metadata from YouTube API
│   ├── fetch_transcripts.py   # Downloads transcripts via youtube-transcript-api
│   └── chunk_embed_store.py   # Chunks, embeds, upserts into Pinecone
├── api/
│   ├── main.py                # FastAPI app — /api/query + /health
│   ├── rag.py                 # RAG pipeline: embed → search → Claude
│   └── prompts.py             # System prompt + context builder
├── frontend/
│   └── index.html             # Single-page chat UI
├── data/                      # Created by ingestion scripts (gitignored)
│   ├── videos.json
│   └── transcripts/
├── .env.example
├── requirements.txt
├── vercel.json
└── README.md
```
