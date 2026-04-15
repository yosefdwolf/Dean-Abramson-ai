"""
Processes all saved transcripts: chunks the text, generates embeddings,
and upserts vectors into Pinecone.

Run once after fetch_transcripts.py, then re-run when new videos are published.

Run: python ingestion/chunk_embed_store.py
"""

import json
import os
import time
import uuid
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from config import (
    TRANSCRIPTS_DIR,
    PINECONE_INDEX_NAME,
    PINECONE_DIMENSION,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]

# Batch size for Pinecone upserts (max 100 vectors per request)
UPSERT_BATCH_SIZE = 100


def seconds_to_label(seconds: float) -> str:
    """Converts seconds to MM:SS or H:MM:SS label."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def chunk_segments(segments: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """
    Merges transcript segments into chunks of approximately chunk_size words.
    Returns list of {text, start_seconds, timestamp_label}.
    """
    chunks = []
    current_words = []
    current_start = None
    word_count = 0

    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue

        words = text.split()
        seg_start = segment["start"]

        if current_start is None:
            current_start = seg_start

        current_words.extend(words)
        word_count += len(words)

        if word_count >= chunk_size:
            chunk_text = " ".join(current_words)
            chunks.append({
                "text": chunk_text,
                "start_seconds": current_start,
                "timestamp_label": seconds_to_label(current_start),
            })

            # Keep overlap words from end for next chunk
            overlap_words = current_words[-overlap:] if overlap > 0 else []
            current_words = overlap_words
            word_count = len(overlap_words)
            # Find the start time of the first overlap word (approximate)
            current_start = seg_start

    # Flush remaining words
    if current_words:
        chunks.append({
            "text": " ".join(current_words),
            "start_seconds": current_start or 0,
            "timestamp_label": seconds_to_label(current_start or 0),
        })

    return chunks


def build_vectors(transcript_data: dict, model: SentenceTransformer) -> list[dict]:
    """
    Chunks a transcript, embeds each chunk, and returns Pinecone-ready vectors.
    """
    video_id = transcript_data["video_id"]
    title = transcript_data["title"]
    published_at = transcript_data["published_at"]
    youtube_url = transcript_data["youtube_url"]
    segments = transcript_data["segments"]

    chunks = chunk_segments(segments, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        return []

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    vectors = []
    for chunk, embedding in zip(chunks, embeddings):
        vector_id = str(uuid.uuid4())
        ts = int(chunk["start_seconds"])
        url_with_timestamp = f"{youtube_url}&t={ts}s"

        vectors.append({
            "id": vector_id,
            "values": embedding.tolist(),
            "metadata": {
                "video_id": video_id,
                "title": title,
                "chunk_text": chunk["text"],
                "start_seconds": ts,
                "timestamp_label": chunk["timestamp_label"],
                "youtube_url": url_with_timestamp,
                "published_at": published_at,
            },
        })

    return vectors


def upsert_in_batches(index, vectors: list[dict]):
    """Upserts vectors to Pinecone in batches."""
    for i in range(0, len(vectors), UPSERT_BATCH_SIZE):
        batch = vectors[i : i + UPSERT_BATCH_SIZE]
        index.upsert(vectors=batch)
        time.sleep(0.1)


def main():
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=PINECONE_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait for index to be ready
        time.sleep(5)

    index = pc.Index(PINECONE_INDEX_NAME)

    # Load set of already-uploaded video IDs to avoid re-processing
    uploaded_file = os.path.join(os.path.dirname(TRANSCRIPTS_DIR), "uploaded.txt")
    if os.path.exists(uploaded_file):
        with open(uploaded_file, "r") as f:
            already_uploaded = set(line.strip() for line in f if line.strip())
    else:
        already_uploaded = set()

    transcript_files = list(Path(TRANSCRIPTS_DIR).glob("*.json"))
    new_files = [f for f in transcript_files if f.stem not in already_uploaded]
    print(f"Found {len(transcript_files)} transcripts, {len(new_files)} new to upload")

    if not new_files:
        print("Nothing new to upload.")
        return

    total_vectors = 0

    for i, filepath in enumerate(new_files, 1):
        with open(filepath, "r", encoding="utf-8") as f:
            transcript_data = json.load(f)

        title = transcript_data.get("title", filepath.stem)
        print(f"[{i}/{len(new_files)}] Processing: {title[:60]}")

        vectors = build_vectors(transcript_data, model)

        if not vectors:
            print(f"  → No chunks generated, skipping")
            continue

        upsert_in_batches(index, vectors)

        # Mark as uploaded
        with open(uploaded_file, "a") as f:
            f.write(filepath.stem + "\n")
        total_vectors += len(vectors)
        print(f"  → Upserted {len(vectors)} vectors")

    stats = index.describe_index_stats()
    print(f"\nDone! Total vectors upserted this run: {total_vectors}")
    print(f"Pinecone index total vectors: {stats.total_vector_count}")


if __name__ == "__main__":
    main()
