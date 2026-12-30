# backend/app.py
# FastAPI server for VoxGuard deepfake audio detection

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import asyncio

from .detector import analyze_audio_bytes

# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(title="VoxGuard Backend", version="0.1.0")

# CORS: allow all origins so teammate's Live Server / index.html can talk to localhost:8000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health Check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "voxguard-backend"}


# ── REST Analyze Endpoint ───────────────────────────────────────────────────

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Accept an uploaded audio file, run detection, return JSON result."""
    bytes_data = await file.read()
    # Run the blocking detector in a worker thread so the event loop isn't blocked
    result = await asyncio.to_thread(analyze_audio_bytes, bytes_data)
    return result


# ── WebSocket Live Endpoint ─────────────────────────────────────────────────

@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            # Run analysis in a worker thread
            result = await asyncio.to_thread(analyze_audio_bytes, data)
            # Send back the JSON result
            await websocket.send_json(result)
    except WebSocketDisconnect:
        # Clean disconnect — just exit
        pass
    except Exception:
        # Any other error (including codec/formats issues) — close cleanly
        try:
            await websocket.close()
        except Exception:
            pass