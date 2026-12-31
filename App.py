"""
Stage 4: Streamlit UI

Paste a YouTube URL -> runs the full pipeline (transcribe -> extract claims ->
match timestamps) -> renders an embedded player where clicking any claim seeks
the video to that exact moment.

If a video has already been processed, the saved JSON is reused instead of
re-running the pipeline, so repeat demos are instant.

Run with:
    streamlit run app.py
"""

import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import yt_dlp

from transcribe import download_audio, transcribe_audio
from extract_claims import chunk_by_time, extract_claims_for_chunk
from match_timestamps import get_candidate_segments, match_claim_to_timestamp

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Spoken-word index", layout="wide")


@st.cache_resource
def load_embedding_model():
    """Loaded once and reused — the model takes a few seconds to initialise."""
    from sentence_transformers import SentenceTransformer
    from match_timestamps import MODEL_NAME
    return SentenceTransformer(MODEL_NAME)


def get_video_id(url: str) -> str:
    """Resolve the video id without downloading anything, so we can check the cache first."""
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return info["id"], info.get("title", "Untitled")


def cached_result_path(video_id: str) -> Path:
    return OUTPUT_DIR / f"{video_id}_final.json"


def run_pipeline(url: str, model_size: str, status) -> dict:
    status.write("Downloading audio")
    audio_path, video_id, title = download_audio(url)

    status.write(f"Transcribing with faster-whisper ({model_size}) — the slow part")
    segments = transcribe_audio(audio_path, model_size=model_size)

    status.write("Grouping transcript into chunks")
    chunks = chunk_by_time(segments)

    status.write(f"Extracting claims from {len(chunks)} chunks via local model")
    chunk_results = []
    for i, chunk in enumerate(chunks, start=1):
        status.write(f"Extracting claims — chunk {i} of {len(chunks)}")
        chunk_results.append({
            "chunk_start": chunk["start"],
            "chunk_end": chunk["end"],
            "claims": extract_claims_for_chunk(chunk),
        })

    status.write("Matching claims to timestamps")
    embed_model = load_embedding_model()
    final_claims = []
    for chunk in chunk_results:
        candidates = get_candidate_segments(segments, chunk["chunk_start"], chunk["chunk_end"])
        for claim_text in chunk["claims"]:
            timestamp, matched_text, score = match_claim_to_timestamp(
                embed_model, claim_text, candidates
            )
            final_claims.append({
                "claim": claim_text,
                "timestamp": timestamp,
                "matched_segment_text": matched_text,
                "match_score": round(score, 3),
            })

    result = {
        "video_id": video_id,
        "title": title,
        "url": url,
        "claims": final_claims,
    }

    with open(cached_result_path(video_id), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def format_timestamp(seconds) -> str:
    if seconds is None:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def render_player_and_claims(result: dict):
    """
    Player and claim list live in one HTML component so clicking a claim calls
    player.seekTo() directly in JS — instant, with no page reload.
    """
    claims = [c for c in result["claims"] if c["timestamp"] is not None]
    claims.sort(key=lambda c: c["timestamp"])

    claims_payload = json.dumps([
        {"claim": c["claim"], "t": c["timestamp"], "label": format_timestamp(c["timestamp"])}
        for c in claims
    ])

    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=Inter:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --ink: #1B2430;
    --paper: #E8E6E1;
    --paper-dim: #9AA3AE;
    --amber: #C8963E;
    --rule: #2C3846;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--ink);
    color: var(--paper);
    font-family: Inter, system-ui, sans-serif;
  }
  .wrap {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 28px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .wrap { grid-template-columns: 1fr; }
  }
  .player-frame {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #000;
    border: 1px solid var(--rule);
  }
  .player-frame iframe { position: absolute; inset: 0; width: 100%; height: 100%; border: 0; }
  .list-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--rule);
    color: var(--paper-dim);
    font-size: 13px;
  }
  ol.claims { list-style: none; margin: 0; padding: 0; max-height: 62vh; overflow-y: auto; }
  ol.claims li { border-bottom: 1px solid var(--rule); }
  button.claim {
    all: unset;
    cursor: pointer;
    display: grid;
    grid-template-columns: 52px minmax(0, 1fr);
    gap: 14px;
    width: 100%;
    padding: 13px 6px;
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 15.5px;
    line-height: 1.45;
    color: var(--paper);
  }
  button.claim:hover { background: #222D3B; }
  button.claim:focus-visible { outline: 2px solid var(--amber); outline-offset: -2px; }
  .t {
    font-family: Inter, sans-serif;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
    color: var(--paper-dim);
    padding-top: 3px;
  }
  li.active button.claim { background: #232F3E; }
  li.active .t { color: var(--amber); }
  li.active .text { box-shadow: inset 2px 0 0 var(--amber); padding-left: 10px; margin-left: -12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="player-frame"><div id="player"></div></div>
  <div>
    <div class="list-head">
      <span>CLAIM_COUNT claims found</span>
      <span>Click to jump</span>
    </div>
    <ol class="claims" id="claim-list"></ol>
  </div>
</div>

<script>
  const CLAIMS = CLAIMS_JSON;
  const VIDEO_ID = "VIDEO_ID_HERE";
  let player = null;

  const list = document.getElementById("claim-list");
  CLAIMS.forEach((c, i) => {
    const li = document.createElement("li");
    li.id = "claim-" + i;
    const btn = document.createElement("button");
    btn.className = "claim";
    btn.innerHTML =
      '<span class="t">' + c.label + '</span><span class="text"></span>';
    btn.querySelector(".text").textContent = c.claim;
    btn.addEventListener("click", () => {
      if (player && player.seekTo) {
        player.seekTo(c.t, true);
        player.playVideo();
      }
      document.querySelectorAll("li.active").forEach(el => el.classList.remove("active"));
      li.classList.add("active");
    });
    li.appendChild(btn);
    list.appendChild(li);
  });

  const tag = document.createElement("script");
  tag.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(tag);

  function onYouTubeIframeAPIReady() {
    player = new YT.Player("player", {
      videoId: VIDEO_ID,
      playerVars: { rel: 0, modestbranding: 1 },
    });
  }
  window.onYouTubeIframeAPIReady = onYouTubeIframeAPIReady;
</script>
</body>
</html>
"""

    html = (html
            .replace("CLAIMS_JSON", claims_payload)
            .replace("VIDEO_ID_HERE", result["video_id"])
            .replace("CLAIM_COUNT", str(len(claims))))

    components.html(html, height=620, scrolling=False)


# ---------------- UI ----------------

st.title("Spoken-word index")
st.caption(
    "Paste a YouTube link. Each claim below is linked to the moment it was said — "
    "click one to jump straight there."
)

col_url, col_model = st.columns([4, 1])
with col_url:
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
with col_model:
    model_size = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)

col_run, col_force = st.columns([1, 2])
with col_run:
    go = st.button("Build index", type="primary")
with col_force:
    force = st.checkbox("Reprocess even if already indexed")

if go and url:
    try:
        video_id, title = get_video_id(url)
    except Exception as e:
        st.error(f"Couldn't read that URL: {e}")
        st.stop()

    cache_path = cached_result_path(video_id)

    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as f:
            result = json.load(f)
        st.success(f"Loaded a saved index for “{result['title']}”.")
        st.session_state["result"] = result
    else:
        with st.status("Building index", expanded=True) as status:
            try:
                result = run_pipeline(url, model_size, status)
                status.update(label="Index ready", state="complete", expanded=False)
                st.session_state["result"] = result
            except Exception as e:
                status.update(label="Pipeline failed", state="error")
                st.error(f"{type(e).__name__}: {e}")
                st.stop()

if "result" in st.session_state:
    result = st.session_state["result"]
    st.subheader(result["title"])
    if not any(c["timestamp"] is not None for c in result["claims"]):
        st.warning(
            "No claims could be matched to timestamps for this video. "
            "Try a longer clip, or a larger Whisper model."
        )
    else:
        render_player_and_claims(result)