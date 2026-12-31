"""
Stage 1: YouTube -> Audio -> Timestamped Transcript

Usage:
    python transcribe.py "https://www.youtube.com/watch?v=VIDEO_ID"

Output:
    transcript.json — list of {start, end, text} segments
"""

import sys
import json
import os
from pathlib import Path

import yt_dlp
from faster_whisper import WhisperModel

AUDIO_DIR = Path("audio")
OUTPUT_DIR = Path("output")
AUDIO_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def download_audio(url: str) -> str:
    """Download audio-only stream from YouTube, convert to wav, return file path."""
    out_template = str(AUDIO_DIR / "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        "quiet": False,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info["id"]
        title = info.get("title", "unknown")

    wav_path = AUDIO_DIR / f"{video_id}.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Expected audio file not found: {wav_path}")

    return str(wav_path), video_id, title


def transcribe_audio(audio_path: str, model_size: str = "small"):
    """
    Transcribe audio with word-level timestamps using faster-whisper.
    model_size options: tiny, base, small, medium, large-v3
    On a modest CPU, 'base' or 'small' is the sweet spot.
    """
    print(f"Loading Whisper model: {model_size} (CPU, int8 for speed)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print("Transcribing... (this can take a while on CPU, grab a coffee)")
    # initial_prompt biases the decoder toward correct spelling of tech jargon
    # that often gets phonetically garbled in Hindi/Hinglish speech (e.g. "vibe
    # coding" -> gibberish Devanagari). Edit this per-video if your content has
    # different recurring jargon.
    # condition_on_previous_text=False prevents error compounding / repetition
    # loops on longer or harder audio (a known Whisper failure mode).
    
    segments, info = model.transcribe(
        audio_path,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        initial_prompt=hinglish_prompt,
        condition_on_previous_text=False,
    )

    print(f"Detected language: {info.language} (confidence {info.language_probability:.2f})")

    results = []
    for seg in segments:
        results.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })
        # Print progress so you can see it's alive, not frozen
        print(f"[{seg.start:7.2f}s -> {seg.end:7.2f}s] {seg.text.strip()}")

    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <youtube_url> [model_size]")
        sys.exit(1)

    url = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "small"

    print(f"Step 1/2: Downloading audio from {url}")
    audio_path, video_id, title = download_audio(url)
    print(f"Saved audio to {audio_path}")

    # Sanity check: how long is the actual audio file?
    # Compare this to the last segment's 'end' timestamp after transcription
    # to see if we're losing content at the end vs. in the middle.
    import wave
    with wave.open(audio_path, 'rb') as wf:
        duration = wf.getnframes() / wf.getframerate()
        print(f"Actual audio duration: {duration:.2f}s")

    print(f"Step 2/2: Transcribing with faster-whisper ({model_size})")
    segments = transcribe_audio(audio_path, model_size=model_size)

    output = {
        "video_id": video_id,
        "title": title,
        "url": url,
        "segments": segments,
    }

    out_path = OUTPUT_DIR / f"{video_id}_transcript.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Transcript saved to {out_path}")
    print(f"Total segments: {len(segments)}")


if __name__ == "__main__":
    main()