"""
Stage 2: Transcript -> Time-based Chunks -> LLM Claim Extraction (Ollama, local)

Prerequisite:
    1. Install Ollama: https://ollama.com/download
    2. Pull a model:  ollama pull llama3.2
    3. Make sure Ollama is running (it usually auto-starts as a background service)

Usage:
    python extract_claims.py output/VIDEOID_transcript.json

Output:
    output/VIDEOID_claims.json — list of chunks, each with extracted claims
"""

import sys
import json
import re
from pathlib import Path

import ollama

CHUNK_WINDOW_SECONDS = 75  # group segments into ~75s windows before sending to LLM
MODEL_NAME = "llama3.2"  # local model via Ollama — zero cost, no API key needed


def load_transcript(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_by_time(segments, window_seconds=CHUNK_WINDOW_SECONDS):
    """
    Group consecutive segments into chunks bounded by a time window.
    Returns list of {start, end, text} — one per chunk.
    """
    if not segments:
        return []

    chunks = []
    current_chunk_segments = []

    for seg in segments:
        if not current_chunk_segments:
            # starting a new chunk — anchor it to this segment's start time
            chunk_start = seg["start"]

        current_chunk_segments.append(seg)
        elapsed = seg["end"] - chunk_start

        if elapsed >= window_seconds:
            chunks.append({
                "start": chunk_start,
                "end": current_chunk_segments[-1]["end"],
                "text": " ".join(s["text"] for s in current_chunk_segments),
            })
            current_chunk_segments = []  # next loop iteration will re-anchor chunk_start

    # flush any remaining segments that didn't reach a full window
    if current_chunk_segments:
        chunks.append({
            "start": current_chunk_segments[0]["start"],
            "end": current_chunk_segments[-1]["end"],
            "text": " ".join(s["text"] for s in current_chunk_segments),
        })

    return chunks


EXTRACTION_PROMPT_TEMPLATE = """You are extracting key claims/insights from a segment of a spoken transcript.

Transcript segment (from {start:.1f}s to {end:.1f}s):
\"\"\"
{text}
\"\"\"

Extract the distinct factual claims, arguments, and notable statements made in this segment.
Include factual statements, assertions, arguments, evidence, and positions — even if they are
part of dialogue or procedural speech. Do not filter out statements just because they are
part of a conversation or formal exchange; if the statement asserts a fact or makes an
argument, it belongs.

Rules:
- Each claim should be a single, self-contained sentence.
- Do NOT exclude dialogue, procedural statements, or conversational remarks if they contain
  factual claims or arguments. For example, in a courtroom setting, statements like "the
  defendant was present" or "this law is unconstitutional" are claims even if spoken as
  part of formal dialogue.
- Only exclude pure filler: greetings ("Good morning"), acknowledgments ("Yes, sir"),
  and meta-commentary that adds no informational content.
- If there are no claims in this segment, return an empty list.
- Do not invent anything not present in the text.
- Do not merge two or more distinct statements into a single combined claim.
  Each distinct statement, fact, or assertion should be its own separate entry,
  even if they are related or spoken close together.

Respond with ONLY valid JSON in this exact format, no markdown fences, no preamble:
{{"claims": ["claim 1 text", "claim 2 text"]}}
"""


def extract_claims_for_chunk(chunk):
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        start=chunk["start"], end=chunk["end"], text=chunk["text"]
    )
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2},  # allows natural variation across runs, per user preference
    )
    raw = response["message"]["content"].strip()

    # Defensive cleanup in case the model wraps output in markdown fences anyway
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    # Smaller local models sometimes add trailing/leading chatter despite
    # instructions ("Note: ..." etc). Extract just the {...} JSON object
    # rather than requiring the entire response to be pure JSON.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)

    try:
        parsed = json.loads(raw)
        claims = parsed.get("claims", [])
    except json.JSONDecodeError:
        print(f"  [WARN] Could not parse JSON for chunk {chunk['start']:.1f}-{chunk['end']:.1f}s")
        print(f"  Raw response: {raw[:200]}")
        claims = []

    return claims


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_claims.py <transcript_json_path>")
        sys.exit(1)

    transcript_path = sys.argv[1]
    data = load_transcript(transcript_path)
    segments = data["segments"]

    print(f"Loaded transcript: {data['title']}")
    print(f"Total segments: {len(segments)}")

    chunks = chunk_by_time(segments, CHUNK_WINDOW_SECONDS)
    print(f"Grouped into {len(chunks)} time-based chunks (~{CHUNK_WINDOW_SECONDS}s each)")

    results = []
    for i, chunk in enumerate(chunks):
        print(f"\n[{i+1}/{len(chunks)}] Extracting claims for {chunk['start']:.1f}s -> {chunk['end']:.1f}s")
        claims = extract_claims_for_chunk(chunk)
        for c in claims:
            print(f"    - {c}")

        results.append({
            "chunk_start": chunk["start"],
            "chunk_end": chunk["end"],
            "chunk_text": chunk["text"],
            "claims": claims,
        })

        # no sleep needed — local Ollama has no rate limits

    output = {
        "video_id": data["video_id"],
        "title": data["title"],
        "url": data["url"],
        "chunks": results,
    }

    out_path = Path(transcript_path).parent / f"{data['video_id']}_claims.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    total_claims = sum(len(c["claims"]) for c in results)
    print(f"\nDone. {total_claims} claims extracted across {len(chunks)} chunks.")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()