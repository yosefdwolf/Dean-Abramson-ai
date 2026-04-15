"""
Downloads English transcripts for all videos listed in data/videos.json.
Saves each transcript as data/transcripts/{video_id}.json.
Skips videos where transcripts are unavailable.

Run: python ingestion/fetch_transcripts.py
"""

import json
import os
import time
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
from config import VIDEOS_FILE, TRANSCRIPTS_DIR, DATA_DIR

# Seconds to wait between successful requests
REQUEST_DELAY = 1.5
# How long to wait after a 429 before retrying
RATE_LIMIT_BACKOFF = 60
MAX_RETRIES = 3


def fetch_transcript(video_id: str) -> list[dict] | None:
    """
    Returns list of transcript segments: [{text, start, duration}, ...]
    Returns None if transcript unavailable.

    Strategy:
    1. Try English manually-uploaded or auto-generated transcript
    2. If not found, list all available transcripts and take the first one
       (handles auto-generated captions that aren't tagged as 'en')
    """
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
    except TranscriptsDisabled:
        return None
    except Exception as e:
        print(f"  Unexpected error for {video_id}: {e}")
        return None

    # Priority 1: manually created English transcript
    try:
        return transcript_list.find_manually_created_transcript(["en", "en-US"]).fetch()
    except NoTranscriptFound:
        pass

    # Priority 2: auto-generated English transcript
    try:
        return transcript_list.find_generated_transcript(["en", "en-US"]).fetch()
    except NoTranscriptFound:
        pass

    # Priority 3: any available transcript (auto-generated in any language)
    try:
        transcript = next(iter(transcript_list))
        return transcript.fetch()
    except StopIteration:
        return None


def fetch_transcript_with_retry(video_id: str) -> list[dict] | None:
    """Wraps fetch_transcript with retry logic for 429 rate limit errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fetch_transcript(video_id)
        except Exception as e:
            if "429" in str(e) or "Too Many Requests" in str(e):
                print(f"  Rate limited. Waiting {RATE_LIMIT_BACKOFF}s before retry {attempt}/{MAX_RETRIES}...")
                time.sleep(RATE_LIMIT_BACKOFF)
            else:
                print(f"  Unexpected error: {e}")
                return None
    print(f"  Failed after {MAX_RETRIES} retries, skipping.")
    return None


def load_skip_list(skip_file: str) -> set:
    """Loads previously skipped video IDs so we don't retry them."""
    if not os.path.exists(skip_file):
        return set()
    with open(skip_file, "r") as f:
        return set(line.strip() for line in f if line.strip())


def save_to_skip_list(skip_file: str, video_id: str):
    """Appends a video ID to the skip list file."""
    with open(skip_file, "a") as f:
        f.write(video_id + "\n")


def main():
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

    skip_file = os.path.join(DATA_DIR, "skipped.txt")
    skipped_ids = load_skip_list(skip_file)
    if skipped_ids:
        print(f"Loaded {len(skipped_ids)} previously skipped videos")

    with open(VIDEOS_FILE, "r", encoding="utf-8") as f:
        videos = json.load(f)

    print(f"Processing {len(videos)} videos...")

    success_count = 0
    skip_count = 0

    for i, video in enumerate(videos, 1):
        video_id = video["video_id"]
        title = video["title"]
        out_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")

        # Skip if already downloaded
        if os.path.exists(out_path):
            print(f"[{i}/{len(videos)}] Already exists: {title[:60]}")
            success_count += 1
            continue

        # Skip if previously confirmed unavailable
        if video_id in skipped_ids:
            skip_count += 1
            continue

        print(f"[{i}/{len(videos)}] Fetching: {title[:60]}")
        transcript = fetch_transcript_with_retry(video_id)

        if transcript is None:
            print(f"  → No transcript available, skipping")
            save_to_skip_list(skip_file, video_id)
            skip_count += 1
            continue

        data = {
            "video_id": video_id,
            "title": video["title"],
            "published_at": video["published_at"],
            "youtube_url": video["youtube_url"],
            "segments": transcript,
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        success_count += 1
        print(f"  → Saved {len(transcript)} segments")

        # Polite delay between requests — slow enough to avoid rate limiting
        time.sleep(REQUEST_DELAY)

    print(f"\nDone: {success_count} saved, {skip_count} skipped (no transcript)")


if __name__ == "__main__":
    main()
