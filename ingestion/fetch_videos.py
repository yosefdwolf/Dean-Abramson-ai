"""
Fetches all video IDs, titles, and publish dates from Prof. Abramson's YouTube channel.
Saves results to data/videos.json.

Uses the uploads playlist approach — more reliable and quota-efficient than search.

Run: python ingestion/fetch_videos.py
"""

import os
import json
import time
import requests
from config import VIDEOS_FILE, DATA_DIR
from dotenv import load_dotenv

load_dotenv()

YOUTUBE_API_KEY = os.environ["YOUTUBE_API_KEY"]
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"


def resolve_channel_id(handle_or_id: str) -> str:
    """
    Accepts either:
      - A bare channel ID starting with UC...
      - A @handle (with or without @)
      - A channel username

    Returns the channel ID.
    """
    # Already looks like a channel ID
    if handle_or_id.startswith("UC"):
        print(f"Using channel ID directly: {handle_or_id}")
        return handle_or_id

    handle = handle_or_id.lstrip("@")

    # Try forHandle first (works for channels with a @handle)
    for param_name in ("forHandle", "forUsername"):
        response = requests.get(
            f"{YOUTUBE_API_BASE}/channels",
            params={"key": YOUTUBE_API_KEY, param_name: handle, "part": "id"},
            timeout=30,
        )
        response.raise_for_status()
        items = response.json().get("items", [])
        if items:
            channel_id = items[0]["id"]
            print(f"Resolved '{handle_or_id}' via {param_name} → {channel_id}")
            return channel_id

    raise ValueError(
        f"Could not resolve '{handle_or_id}' to a channel ID.\n"
        "Please find the channel ID manually:\n"
        "  1. Go to the channel on YouTube\n"
        "  2. View Page Source (Ctrl+U)\n"
        "  3. Search for 'externalId' or 'channelId' — it starts with UC\n"
        "  4. Paste it as CHANNEL_ID in ingestion/config.py"
    )


def get_uploads_playlist_id(channel_id: str) -> str:
    """Gets the uploads playlist ID for a channel (always UU + rest of channel ID)."""
    response = requests.get(
        f"{YOUTUBE_API_BASE}/channels",
        params={
            "key": YOUTUBE_API_KEY,
            "id": channel_id,
            "part": "contentDetails",
        },
        timeout=30,
    )
    response.raise_for_status()
    items = response.json().get("items", [])
    if not items:
        raise ValueError(f"Channel not found: {channel_id}")
    playlist_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    print(f"Uploads playlist ID: {playlist_id}")
    return playlist_id


def fetch_all_videos(uploads_playlist_id: str) -> list[dict]:
    """
    Pages through the uploads playlist to get every video.
    Much more reliable than the search endpoint for getting all videos.
    """
    videos = []
    page_token = None

    while True:
        params = {
            "key": YOUTUBE_API_KEY,
            "playlistId": uploads_playlist_id,
            "part": "snippet",
            "maxResults": 50,
        }
        if page_token:
            params["pageToken"] = page_token

        response = requests.get(
            f"{YOUTUBE_API_BASE}/playlistItems", params=params, timeout=30
        )
        response.raise_for_status()
        data = response.json()

        for item in data.get("items", []):
            snippet = item["snippet"]
            resource = snippet.get("resourceId", {})
            video_id = resource.get("videoId")
            if not video_id:
                continue

            videos.append({
                "video_id": video_id,
                "title": snippet["title"],
                "published_at": snippet.get("publishedAt", ""),
                "description": snippet.get("description", "")[:500],
                "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
            })

        print(f"  Fetched {len(videos)} videos so far...")

        page_token = data.get("nextPageToken")
        if not page_token:
            break

        time.sleep(0.3)

    return videos


def main():
    from config import CHANNEL_ID

    os.makedirs(DATA_DIR, exist_ok=True)

    channel_id = resolve_channel_id(CHANNEL_ID)
    uploads_playlist_id = get_uploads_playlist_id(channel_id)
    videos = fetch_all_videos(uploads_playlist_id)

    print(f"Total videos found: {len(videos)}")

    with open(VIDEOS_FILE, "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(videos)} videos to {VIDEOS_FILE}")


if __name__ == "__main__":
    main()
