# 🎙️ Spoken-Word Index

### Turn long YouTube videos into searchable, clickable claims.

\<p align="center">

**An AI-powered tool that extracts meaningful claims from spoken content and links every claim to its exact moment in the original YouTube video.**

\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.12+-blue?logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/AI-Llama%203.2-orange](https://img.shields.io/badge/AI-Llama%203.2-orange)" />
&#x20; \<img src="[https://img.shields.io/badge/Speech%20Recognition-Faster--Whisper-green](https://img.shields.io/badge/Speech%20Recognition-Faster--Whisper-green)" />
&#x20; \<img src="[https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)" />
&#x20; \<img src="[https://img.shields.io/badge/LLM-Local%20Execution-purple](https://img.shields.io/badge/LLM-Local%20Execution-purple)" />
&#x20; \<img src="[https://img.shields.io/badge/API%20Key-Not%20Required-success](https://img.shields.io/badge/API%20Key-Not%20Required-success)" />
\</p>

---

## 📌 Overview

Ever watched a long lecture, podcast, interview, or discussion and struggled to find a particular statement?

Reading an entire transcript is time-consuming. Watching the whole video again just to verify one claim is even more frustrating.

**Spoken-Word Index solves this problem.**

Simply paste a YouTube URL, and the application:

- 🎧 Extracts audio from the video.
- 📝 Converts speech into timestamped text.
- 🧠 Uses a local AI model to identify important claims and statements.
- 🔍 Matches each claim with the most relevant part of the transcript.
- ⏱️ Assigns a timestamp to every matched claim.
- ▶️ Lets you click a claim and jump directly to that moment in the YouTube video.

**The result? A clickable index of the important things said in a video.**

---

## ✨ Key Features

| Feature                     | Description                                                                    |
| --------------------------- | ------------------------------------------------------------------------------ |
| 🎥 YouTube Integration      | Process videos directly using a YouTube URL.                                   |
| 🎙️ Automatic Transcription | Convert spoken audio into timestamped text using Faster-Whisper.               |
| 🧠 AI Claim Extraction      | Extract factual claims, arguments, and meaningful statements using Llama 3.2.  |
| 🔗 Semantic Matching        | Match rewritten claims with transcript segments based on meaning.              |
| ⏱️ Timestamp Detection      | Automatically identify the most relevant moment for each claim.                |
| ▶️ Interactive Playback     | Click any claim to jump to its corresponding video timestamp.                  |
| 💾 Result Caching           | Reuse previously generated results instead of processing the same video again. |
| 🔄 Reprocessing             | Rebuild the index whenever required.                                           |
| 🔒 Local AI Processing      | Run the language model locally through Ollama.                                 |
| 💸 No Paid API Required     | No Gemini, Claude, or other paid LLM API key is needed.                        |

---

## ⚙️ How It Works

The application follows a four-stage AI processing pipeline.

\<p align="center">
&#x20; \<b>YouTube Video → Audio → Transcript → Claims → Timestamp Matching → Interactive Index\</b>
\</p>

### 1️⃣ Audio Extraction & Transcription

- Downloads audio from YouTube using `yt-dlp`.
- Converts downloaded audio into WAV format using FFmpeg.
- Uses `faster-whisper` for speech recognition.
- Generates transcript segments with start and end timestamps.

**Output:** `output/<video_id>_transcript.json`

### 2️⃣ AI-Powered Claim Extraction

- Divides the transcript into chunks of approximately 75 seconds.
- Sends each chunk to the locally running Llama 3.2 model.
- Extracts factual claims, arguments, and meaningful statements.
- Filters out greetings, filler words, and unnecessary small talk.
- Stores the extracted claims in structured JSON format.

**Output:** `output/<video_id>_claims.json`

### 3️⃣ Semantic Timestamp Matching

Since AI-generated claims may be rewritten rather than copied word-for-word, simple text matching is not sufficient.

This stage uses semantic similarity to identify the correct timestamp.

**Process:**

1. Select relevant transcript segments around the claim's original chunk.
2. Generate sentence embeddings using `all-MiniLM-L6-v2`.
3. Calculate cosine similarity using `scikit-learn`.
4. Select the transcript segment with the highest similarity.
5. Assign its starting timestamp to the claim.

**Output:** `output/<video_id>_final.json`

### 4️⃣ Interactive Web Application

The final results are displayed through a Streamlit interface.

- Embedded YouTube video player.
- Claims displayed in chronological order.
- Clickable claims with associated timestamps.
- Direct video navigation using the YouTube IFrame API.
- Previously processed videos load from cached JSON results.

**The entire experience is accessible through a simple web interface.**

---

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[YouTube URL] --> B[yt-dlp]
    B --> C[Audio Download]
    C --> D[FFmpeg]
    D --> E[WAV Audio]
    E --> F[Faster-Whisper]
    F --> G[Timestamped Transcript]
    G --> H[Transcript Chunking]
    H --> I[Ollama + Llama 3.2]
    I --> J[Claim Extraction]
    J --> K[Sentence Transformers]
    G --> K
    K --> L[Cosine Similarity]
    L --> M[Timestamp Matching]
    M --> N[Final JSON Output]
    N --> O[Streamlit Web App]
    O --> P[Interactive YouTube Player]
    P --> Q[Click Claim → Jump to Timestamp]
```

---

## 🛠️ Technology Stack

This project combines speech recognition, local language models, semantic search, and web development.

| Technology               | Purpose                                          |
| ------------------------ | ------------------------------------------------ |
| 🐍 Python                | Core programming language                        |
| 🎧 yt-dlp                | YouTube audio downloading                        |
| 🔊 FFmpeg                | Audio conversion to WAV                          |
| 📝 Faster-Whisper        | Speech-to-text transcription                     |
| 🦙 Llama 3.2 (3B)        | AI-based claim extraction                        |
| 🖥️ Ollama               | Local LLM execution                              |
| 🔢 Sentence Transformers | Text embedding generation                        |
| 🧩 all-MiniLM-L6-v2      | Semantic representation of text                  |
| 📊 Scikit-learn          | Cosine similarity calculation                    |
| 🌐 Streamlit             | Interactive web interface                        |
| ▶️ YouTube IFrame API    | Embedded video playback and timestamp navigation |
| ⚙️ python-dotenv         | Optional environment configuration               |

---

## 📂 Project Structure

```text
Spoken-Word-Index/
│
├── app.py
│
├── transcribe.py
├── extract_claims.py
├── match_timestamps.py
│
├── requirements.txt
├── .gitignore
├── .env                  # Optional
│
├── audio/
│   └── Downloaded WAV files
│
├── output/
│   ├── <video_id>_transcript.json
│   ├── <video_id>_claims.json
│   └── <video_id>_final.json
│
└── venv/
```

### Main Files

- **`transcribe.py`** – Downloads audio and generates timestamped transcripts.
- **`extract_claims.py`** – Uses Llama 3.2 to extract meaningful claims.
- **`match_timestamps.py`** – Matches extracted claims with transcript segments.
- **`app.py`** – Runs the complete processing pipeline and provides the Streamlit interface.
- **`requirements.txt`** – Contains the required Python dependencies.

---

## 🚀 Getting Started

Follow these steps to run Spoken-Word Index locally.

### Prerequisites

Make sure you have the following installed:

- Python 3.12 or newer
- FFmpeg
- Ollama

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Spoken-Word-Index
```

### 2. Install FFmpeg

On Windows, use:

```powershell
winget install ffmpeg
```

Restart your terminal and verify the installation:

```bash
ffmpeg -version
```

### 3. Install Ollama and Download the Model

Install Ollama from:

[https://ollama.com/](https://ollama.com/)

Download Llama 3.2:

```bash
ollama pull llama3.2
```

### 4. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```powershell
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

🎉 **You're ready to build your first Spoken-Word Index!**

---

## 💻 Alternative: Run Each Pipeline Stage Separately

You can also execute each stage independently for testing and debugging.

**Step 1: Transcription**

```bash
python transcribe.py "https://www.youtube.com/watch?v=VIDEO_ID" small
```

**Step 2: Claim Extraction**

```bash
python extract_claims.py output/VIDEO_ID_transcript.json
```

**Step 3: Timestamp Matching**

```bash
python match_timestamps.py output/VIDEO_ID_transcript.json output/VIDEO_ID_claims.json
```

**Step 4: Launch the Web Application**

```bash
streamlit run app.py
```

---

## 🧪 Testing & Observations

The project was tested on a few short video clips to evaluate transcription, claim extraction, and semantic matching.

| Test Case                          | Observation                                                                          |
| ---------------------------------- | ------------------------------------------------------------------------------------ |
| English movie clip (\~2.5 minutes) | 27 transcript segments with English detected at 0.99 confidence.                     |
| English claim matching             | Six claims matched correctly, with similarity scores between 0.87 and 0.98.          |
| Court-scene short (\~1 minute)     | Prompt improvements increased extracted claims from 7 to 11.                         |
| Weak semantic match                | A loose match received a score of 0.54, indicating the need for manual verification. |
| Hinglish short                     | English technical terms mixed with Hindi speech were transcribed poorly.             |

**Key Observation:** The system performs better on clean English speech. Semantic matching is particularly effective when the extracted claim and the original spoken statement express similar meanings.

*Note: These are early tests, not results from a formal benchmark.*

---

## ⚠️ Current Limitations

Spoken-Word Index is an evolving project. Some limitations remain:

- **Language Support:** Hinglish and code-mixed speech are not handled reliably yet.
- **Claim Accuracy:** The smaller 3B language model may occasionally miss or merge claims.
- **Long Videos:** Extensive testing on long-duration videos has not yet been performed.
- **Matching Reliability:** Similarity scores indicate semantic closeness, not factual correctness.
- **Non-Verbatim Claims:** Extracted claims may be paraphrased rather than exact quotations.
- **Language Dependency:** The embedding model is primarily English-focused.
- **Performance:** Processing speed depends on the available hardware.
- **Video Restrictions:** Private and age-restricted videos have not been tested.
- **Topic Organization:** Claims are currently displayed in one chronological list without chapter or topic grouping.

---

## 🔮 Future Improvements

Potential directions for further development include:

- 🌍 Better support for multilingual and Hinglish transcription.
- 🎯 Improved claim extraction and timestamp accuracy.
- 📚 Topic-based claim grouping and automatic chapter generation.
- 🔎 Search and filtering across extracted claims.
- 📈 More extensive evaluation using labelled datasets.
- ⚡ Performance improvements for longer videos.
- 🧠 Experimentation with more capable local language models.
- 📊 Better visualization of claim matching confidence.

---

## 🔐 Privacy & Cost

One of the key design decisions behind this project is the use of locally executed AI models.

- Claim extraction runs locally through Ollama.
- No paid LLM API key is required.
- No subscription to a hosted LLM API is needed for the pipeline.
- Speech recognition and semantic matching run locally.

**Note:** YouTube audio is downloaded for processing, and the application uses the embedded YouTube player for playback. Local LLM execution does not mean every part of the workflow is offline.

---

## 👩‍💻 Author

**Twinkle Singh**

Developed as an AI-powered project exploring:

- Natural Language Processing (NLP)
- Automatic Speech Recognition (ASR)
- Large Language Models (LLMs)
- Semantic Similarity
- Text Embeddings
- AI-powered Information Retrieval

---

## ⭐ Support

If you find this project interesting or useful, consider giving it a ⭐ on GitHub!

Your support and feedback are always appreciated.

\<p align="center">   \<b>🎙️ Spoken-Word Index\</b>   \<br/>   \<i>Don't just watch a video. Explore what was actually said.\</i> \</p>

