"""
Transcribes all videos using Whisper. Downloads audio one at a time,
transcribes, saves transcript text, deletes audio immediately.

Safe to stop and restart at any time — already-transcribed videos are skipped.

Run: python ingestion/whisper_transcribe.py
"""

import json
import os
import tempfile
import time
import yt_dlp
from faster_whisper import WhisperModel
from config import VIDEOS_FILE, TRANSCRIPTS_DIR, DATA_DIR

WHISPER_MODEL = "base"


def download_audio(video_id: str, output_base: str) -> str:
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        "format": "worstaudio/bestaudio",
        "outtmpl": output_base + ".%(ext)s",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        ext = info["ext"]
    return f"{output_base}.{ext}"


def transcribe_audio(audio_path: str, model: WhisperModel) -> list[dict]:
    segments, _ = model.transcribe(audio_path, beam_size=5, language="en")
    return [
        {"text": seg.text.strip(), "start": seg.start, "duration": seg.end - seg.start}
        for seg in segments
    ]


def load_skip_list(skip_file: str) -> set:
    if not os.path.exists(skip_file):
        return set()
    with open(skip_file, "r") as f:
        return set(line.strip() for line in f if line.strip())


def save_to_skip_list(skip_file: str, video_id: str):
    with open(skip_file, "a") as f:
        f.write(video_id + "\n")


def main():
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

    skip_file = os.path.join(DATA_DIR, "whisper_skipped.txt")
    skipped_ids = load_skip_list(skip_file)

    with open(VIDEOS_FILE, "r", encoding="utf-8") as f:
        videos = json.load(f)

    # Count what needs doing
    remaining = [
        v for v in videos
        if not os.path.exists(os.path.join(TRANSCRIPTS_DIR, f"{v['video_id']}.json"))
        and v["video_id"] not in skipped_ids
    ]
    print(f"Total videos: {len(videos)}")
    print(f"Already done: {len(videos) - len(remaining)}")
    print(f"To process: {len(remaining)}")

    if not remaining:
        print("All videos already transcribed!")
        return

    print(f"\nLoading Whisper model: {WHISPER_MODEL}...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    print("Model ready.\n")

    success = 0
    failed = 0

    for i, video in enumerate(remaining, 1):
        video_id = video["video_id"]
        title = video["title"]
        out_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.json")

        print(f"[{i}/{len(remaining)}] {title[:70]}")

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                audio_base = os.path.join(tmpdir, video_id)
                audio_path = download_audio(video_id, audio_base)
                size_mb = os.path.getsize(audio_path) / (1024 * 1024)
                print(f"  Audio: {size_mb:.1f}MB — transcribing...")

                segments = transcribe_audio(audio_path, model)
            # audio deleted here automatically

            if not segments:
                print(f"  → Empty transcript, skipping")
                save_to_skip_list(skip_file, video_id)
                failed += 1
                continue

            data = {
                "video_id": video_id,
                "title": title,
                "published_at": video["published_at"],
                "youtube_url": video["youtube_url"],
                "segments": segments,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

            success += 1
            print(f"  → Saved ({len(segments)} segments)")

        except Exception as e:
            err = str(e)
            if "429" in err or "Too Many Requests" in err:
                print(f"  → Rate limited by YouTube. Waiting 60s...")
                time.sleep(60)
            elif "Private video" in err or "unavailable" in err.lower():
                print(f"  → Video unavailable, skipping")
                save_to_skip_list(skip_file, video_id)
                failed += 1
            else:
                print(f"  → Error: {err[:120]}")
                failed += 1

        time.sleep(1)

    print(f"\nDone. Saved: {success}, Failed/skipped: {failed}")
    print(f"Transcripts in: {TRANSCRIPTS_DIR}")


if __name__ == "__main__":
    main()
