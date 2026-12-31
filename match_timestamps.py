"""
Stage 3: Claims -> Precise Timestamp Matching (via sentence embeddings)

For each claim extracted in Stage 2, find the transcript segment (from Stage 1)
that is most semantically similar to it, and use that segment's start time as
the claim's precise timestamp. Search is restricted to segments within the
claim's originating chunk (+/- a small buffer) to avoid false matches to
unrelated parts of the video.

Prerequisite:
    pip install sentence-transformers scikit-learn

Usage:
    python match_timestamps.py output/VIDEOID_transcript.json output/VIDEOID_claims.json

Output:
    output/VIDEOID_final.json — claims with precise timestamps, ready for the UI
"""

import sys
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, well-suited for semantic similarity
TIME_BUFFER_SECONDS = 5  # small buffer around chunk boundaries when picking candidates


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_candidate_segments(segments, chunk_start, chunk_end, buffer=TIME_BUFFER_SECONDS):
    """Return only the transcript segments that fall within this claim's originating chunk."""
    lo = chunk_start - buffer
    hi = chunk_end + buffer
    return [s for s in segments if s["end"] >= lo and s["start"] <= hi]


def match_claim_to_timestamp(model, claim_text, candidate_segments):
    """
    Embed the claim and all candidate segments, return the (start_time, matched_text,
    similarity_score) of the best match.
    """
    if not candidate_segments:
        return None, None, 0.0

    claim_embedding = model.encode([claim_text])
    segment_texts = [s["text"] for s in candidate_segments]
    segment_embeddings = model.encode(segment_texts)

    similarities = cosine_similarity(claim_embedding, segment_embeddings)[0]
    best_idx = int(np.argmax(similarities))

    best_segment = candidate_segments[best_idx]
    return best_segment["start"], best_segment["text"], float(similarities[best_idx])


def main():
    if len(sys.argv) < 3:
        print("Usage: python match_timestamps.py <transcript_json> <claims_json>")
        sys.exit(1)

    transcript_path = sys.argv[1]
    claims_path = sys.argv[2]

    transcript_data = load_json(transcript_path)
    claims_data = load_json(claims_path)

    segments = transcript_data["segments"]

    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    final_claims = []

    for chunk in claims_data["chunks"]:
        chunk_start = chunk["chunk_start"]
        chunk_end = chunk["chunk_end"]
        candidates = get_candidate_segments(segments, chunk_start, chunk_end)

        for claim_text in chunk["claims"]:
            timestamp, matched_text, score = match_claim_to_timestamp(
                model, claim_text, candidates
            )
            print(f"  [{timestamp if timestamp is not None else '??'}s] "
                  f"(score={score:.2f}) {claim_text}")

            final_claims.append({
                "claim": claim_text,
                "timestamp": timestamp,
                "matched_segment_text": matched_text,
                "match_score": round(score, 3),
                "source_chunk": {"start": chunk_start, "end": chunk_end},
            })

    output = {
        "video_id": claims_data["video_id"],
        "title": claims_data["title"],
        "url": claims_data["url"],
        "claims": final_claims,
    }

    out_path = Path(claims_path).parent / f"{claims_data['video_id']}_final.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(final_claims)} claims matched to timestamps.")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()