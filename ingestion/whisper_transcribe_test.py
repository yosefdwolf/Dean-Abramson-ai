"""
Test script: downloads audio for ONE video, transcribes with Whisper, deletes audio.
Run this to verify the Whisper pipeline works before processing the full channel.

Run: python ingestion/whisper_transcribe_test.py
"""

import json
import os
import tempfile
import yt_dlp
from faster_whisper import WhisperModel
from config import VIDEOS_FILE, TRANSCRIPTS_DIR, DATA_DIR

# Whisper model size: "tiny" is fastest (lower quality), "base" is a good balance
# Options: tiny, base, small, medium, large-v2
WHISPER_MODEL = "base"


def download_audio(video_id: str, output_path: str) -> str:
    """
    Downloads audio for a YouTube video to output_path.
    Returns the actual file path written.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        # worstaudio gives smallest file — speech quality is fine for Whisper
        "format": "worstaudio/bestaudio",
        "outtmpl": output_path + ".%(ext)s",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        ext = info["ext"]

    return f"{output_path}.{ext}"


def transcribe_audio(audio_path: str, model: WhisperModel) -> list[dict]:
    """
    Transcribes an audio file and returns segments in the same format
    as youtube-transcript-api: [{text, start, duration}, ...]
    """
    segments, _ = model.transcribe(audio_path, beam_size=5, language="en")
    result = []
    for seg in segments:
        result.append({
            "text": seg.text.strip(),
            "start": seg.start,
            "duration": seg.end - seg.start,
        })
    return result


def main():
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

    # Pick the first video from the list as our test subject
    with open(VIDEOS_FILE, "r", encoding="utf-8") as f:
        videos = json.load(f)

    # Find first video that doesn't already have a transcript saved
    test_video = None
    for video in reversed(videos):   # reversed = oldest first, more likely to have content
        out_path = os.path.join(TRANSCRIPTS_DIR, f"{video['video_id']}.json")
        if not os.path.exists(out_path):
            test_video = video
            break

    if not test_video:
        print("All videos already have transcripts!")
        return

    video_id = test_video["video_id"]
    title = test_video["title"]
    print(f"Test video: {title}")
    print(f"URL: {test_video['youtube_url']}")

    # Load Whisper model
    print(f"\nLoading Whisper model: {WHISPER_MODEL} (first run downloads it ~74MB)...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    print("Model loaded.")

    # Download audio to a temp file
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_base = os.path.join(tmpdir, video_id)
        print(f"\nDownloading audio...")
        audio_path = download_audio(video_id, audio_base)
        size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        print(f"Audio downloaded: {size_mb:.1f} MB")

        print(f"Transcribing with Whisper ({WHISPER_MODEL})...")
        segments = transcribe_audio(audio_path, model)
        print(f"Transcription complete: {len(segments)} segments")

    # Audio file deleted automatically when tempdir exits
    print("Audio file deleted.")

    # Save transcript in the standard format
    out_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")
    data = {
        "video_id": video_id,
        "title": title,
        "published_at": test_video["published_at"],
        "youtube_url": test_video["youtube_url"],
        "segments": segments,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to: {out_path}")
    print("\nFirst 3 segments:")
    for seg in segments[:3]:
        print(f"  [{seg['start']:.1f}s] {seg['text']}")


if __name__ == "__main__":
    main()
