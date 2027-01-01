# voxguard-technvya

# VoxGuard — AI Voice Clone Scam Detector

Real-time deepfake voice detection built for the **TechNavya Hackathon**. VoxGuard analyzes uploaded audio clips or live microphone streams to flag AI-cloned scam calls using a CPU-friendly **Wav2Vec2 deepfake classifier** combined with **`librosa` DSP acoustic checks**.

## How It Works

Every audio clip (WAV, MP3, WebM, or OGG) is normalized to mono `float32` at **16,000 Hz** and scored across three signals:

1. **Deepfake ML (`deepfake_prob`, 65% weight):** Lazy-loads `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` on CPU (`model.eval()`) and extracts the class `1` (`fake`) softmax probability. Includes a `USE_MOCK_MODEL = False` fallback flag for DSP-only scoring when model weights are not yet cached.
2. **Spectral Anomaly (`spectral_anomaly`, 20% weight):** Normalized from `librosa.feature.spectral_flatness` to catch unusually uniform or buzzy vocoder artifacts.
3. **Pitch Flatness (`pitch_flatness`, 15% weight):** Normalized from the inverse variance of `f0` (`librosa.yin`) across voiced frames to detect unnaturally smooth synthetic pitch.

### Risk Fusion & Verdicts

```text
risk_score = round((0.65 * deepfake_prob + 0.20 * spectral_anomaly + 0.15 * pitch_flatness) * 100)

Score Range	Verdict
0 – 39	LOW RISK - Likely Real Voice
40 – 69	SUSPICIOUS - Verify Caller
70 – 100	HIGH RISK - Likely AI Clone

voxguard-technvya/
├── backend/
│   ├── app.py           # FastAPI server (CORS, /health, /analyze, /ws/live)
│   └── detector.py      # Audio loader, Wav2Vec2 inference, DSP checks, risk fusion
├── frontend/
│   ├── index.html       # Web UI
│   ├── style.css        # Styling
│   └── app.js           # Upload & live WebSocket client
├── samples/             # Test audio clips (real & AI-cloned)
├── requirements.txt     # Python dependencies
├── CLAUDE.md            # Team lane rules
└── README.md

Tech Stack
Backend: FastAPI, Uvicorn, WebSockets, Python (asyncio.to_thread for non-blocking CPU inference)
ML & DSP: PyTorch, Hugging Face Transformers (Wav2Vec2), Librosa, SoundFile, NumPy
Frontend: HTML, CSS, JavaScript

Getting Started (Backend)
1. Clone the repository
git clone (https://github.com/APJAlex/voxguard-technvya.git)

2. First-time setup (virtual environment & dependencies)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

3. Run the backend server
.\venv\Scripts\Activate.ps1
uvicorn backend.app:app --reload

Health Check: http://localhost:8000/health
Interactive API Docs (Swagger UI): http://localhost:8000/docs

Note: On first inference, Hugging Face downloads Gustking/wav2vec2-large-xlsr-deepfake-audio-classification (~1.2 GB) to the local cache.

API Reference

Method  	Endpoint	        Description
GET	        /health	            Returns {"status": "ok", "service": "voxguard-backend"}
POST    	/analyze	        Accepts a multipart audio file (UploadFile) and returns risk JSON
WS  	    /ws/live	        Accepts raw binary audio chunks and streams back risk JSON

Response Schema

{
Copy path
risk_score: 84
Copy path
verdict: "HIGH RISK - Likely AI Clone"
Copy path
confidence: 0.91

Copy path

signals: {
Copy path
deepfake_prob: 0.89
Copy path
spectral_anomaly: 0.72
Copy path
pitch_flatness: 0.65
Copy path
timestamp: 1735574000

Generating Quick Test Clips

To test real vs. AI-cloned voices locally without extra accounts:

# Quick offline robotic test clip (Windows SAPI via pyttsx3)
python -c "import pyttsx3; e = pyttsx3.init(); e.setProperty('rate', 165); e.save_to_file('Hello, hi! This is an automated voice test.', 'samples/ai_test_local.wav'); e.runAndWait()"

# Realistic neural TTS test clip (via edge-tts)
pip install edge-tts
edge-tts --voice "en-IN-NeerjaNeural" --text "Hello, hi! I am calling from your bank regarding an urgent security alert." --write-media samples/ai_test_scam.mp3

Team & Branch Workflow
feat/backend-ml — Backend & ML (backend/)
feat/frontend-ui — Frontend, Audio & Demo (frontend/, samples/)
Open a Pull Request to merge changes into main.
# AI-Voice_Clone_Detector
