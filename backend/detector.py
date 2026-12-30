# backend/detector.py
# VoxGuard — Deepfake Audio Detection

import io
import numpy as np
import librosa
import soundfile as sf
from typing import Optional, Tuple

# ── Audio loading ────────────────────────────────────────────────────────────

def load_audio_from_bytes(audio_bytes: bytes) -> np.ndarray:
    """Load WAV/MP3/WebM/OGG bytes into mono float32 resampled to 16,000 Hz.

    Returns a 1-D numpy array of float32 values in [-1, 1].
    Guards against empty or very short clips.
    """
    if not audio_bytes:
        raise ValueError("Empty audio bytes provided")

    # Try soundfile first (supports WAV, FLAC, OGG, MP3 via ffmpeg)
    try:
        import soundfile as sf
        data, samplerate = sf.read(io.BytesIO(audio_bytes), always_2d=False)
        # Convert to mono if stereo
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        # Resample if needed
        if samplerate != 16000:
            data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
        return data.astype(np.float32)
    except Exception:
        pass

    # Fallback via librosa (supports many formats)
    try:
        data, samplerate = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if samplerate != 16000:
            data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
        return data.astype(np.float32)
    except Exception as e:
        raise ValueError(f"Could not load audio: {e}")


# ── DSP signals ──────────────────────────────────────────────────────────────

def _normalize(val: float) -> float:
    """Clip and squash a value into [0, 1]."""
    return max(0.0, min(1.0, val))


def spectral_anomaly(audio: np.ndarray, sr: int = 16000) -> float:
    """Normalized spectral flatness (0.0 = tonal, 1.0 = noise-like)."""
    S = librosa.feature.spectral_flatness(y=audio, sr=sr)
    # S shape: (1, n_frames), take mean across frames
    val = float(np.mean(S))
    return _normalize(val)


def pitch_flatness(audio: np.ndarray, sr: int = 16000) -> float:
    """Pitch flatness: inverse variance of fundamental frequency across voiced frames.

    Lower variance → flatter pitch → higher "flatness" score (sounds more synthetic).
    """
    # Use pians to extract fundamental frequency
    f0 = librosa.pyin(
        audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=sr, filter_length=1024
    )
    # f0 returns (value, frame) pairs; values may be nan
    f0_vals = f0[~np.isnan(f0[:, 0])][:, 0] if f0.ndim == 2 else f0[~np.isnan(f0)]
    if len(f0_vals) < 2:
        return 0.5  # neutral when unvoiced
    variance = float(np.var(f0_vals))
    # Inverse variance → higher when pitch is very consistent (flat)
    # Normalize: very flat → low variance → high score; variable → high variance → low score
    # Use a sigmoid-like normalization: 1 / (1 + variance)
    val = 1.0 / (1.0 + variance)
    return _normalize(val)


# ── ML model ─────────────────────────────────────────────────────────────────

USE_MOCK_MODEL = False
_deepfake_model: Optional = None
_deepfake_label_map = {0: "real", 1: "fake"}


def _load_model():
    """Lazy-load the Gustking wav2vec2 deepfake classifier."""
    global USE_MOCK_MODEL, _deepfake_model

    if _deepfake_model is not None:
        return _deepfake_model

    try:
        from transformers import AutoModelForSequenceClassification, AutoFeatureExtractor
        model_name = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
        _deepfake_model = {
            "extractor": AutoFeatureExtractor.from_pretrained(model_name),
            "model": AutoModelForSequenceClassification.from_pretrained(model_name),
        }
        _deepfake_model["model"].eval()
        print(f"[detector] Model loaded: {model_name}")
    except Exception as e:
        print(f"[detector] Model not available, using DSP-only mode: {e}")
        USE_MOCK_MODEL = True
        _deepfake_model = None


def _deepfake_prob_mock(audio: np.ndarray) -> float:
    """Mock DSP-only deepfake probability.

    Uses a simple heuristic: combine spectral anomaly and pitch flatness.
    A higher spectral flatness (noise-like) + very flat pitch → more likely fake.
    """
    sa = spectral_anomaly(audio)
    pf = pitch_flatness(audio)
    # Heuristic: probability increases with spectral flatness and pitch flatness
    prob = 0.4 * sa + 0.6 * (1.0 - pf)  # inverted pf: flat pitch → higher fake prob
    return float(np.clip(prob, 0.0, 1.0))


def deepfake_prob(audio: np.ndarray) -> float:
    """Return class-1 (fake) softmax probability in [0.0, 1.0].

    If USE_MOCK_MODEL is True or the model can't be loaded, returns a
    DSP-only estimated probability.
    """
    if USE_MOCK_MODEL:
        return _deepfake_prob_mock(audio)

    try:
        _load_model()
        if _deepfake_model is None:
            return _deepfake_prob_mock(audio)

        extractor = _deepfake_model["extractor"]
        model = _deepfake_model["model"]

        # Extract features; torch not imported at top level to avoid heavy deps
        import torch
        with torch.no_grad():
            inputs = extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            # Class 1 = fake
            fake_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
        return float(np.clip(fake_prob, 0.0, 1.0))
    except Exception as e:
        print(f"[detector] Model inference failed, falling back to DSP: {e}")
        return _deepfake_prob_mock(audio)


# ── Main analyzer ────────────────────────────────────────────────────────────

import time


def analyze_audio_bytes(audio_bytes: bytes) -> dict:
    """Analyze audio bytes and return risk fusion results.

    Returns exact JSON keys: risk_score, verdict, confidence, signals, timestamp.
    """
    # Load audio
    audio = load_audio_from_bytes(audio_bytes)

    # Ensure minimum length — guard against very short clips
    if len(audio) < 1600:  # less than 0.1s at 16kHz
        # Pad or return low-risk default
        audio = np.pad(audio, (0, 1600 - len(audio)))

    # --- ML signal ---
    dp = deepfake_prob(audio)

    # --- DSP signals ---
    sa = spectral_anomaly(audio)
    pf = pitch_flatness(audio)

    # --- Risk fusion ---
    risk_score = round((0.65 * dp + 0.20 * sa + 0.15 * pf) * 100)
    risk_score = max(0, min(100, risk_score))  # clamp 0–100

    # --- Verdict ---
    if risk_score <= 39:
        verdict = "LOW RISK - Likely Real Voice"
    elif risk_score <= 69:
        verdict = "SUSPICIOUS - Verify Caller"
    else:
        verdict = "HIGH RISK - Likely AI Clone"

    # --- Confidence (softmax-like certainty) ---
    confidence = round(max(dp, 1.0 - dp) * 100)

    # --- Signals dict ---
    signals = {
        "deepfake_prob": round(dp, 4),
        "spectral_anomaly": round(sa, 4),
        "pitch_flatness": round(pf, 4),
    }

    # --- Timestamp ---
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

    return {
        "risk_score": risk_score,
        "verdict": verdict,
        "confidence": f"{confidence}%",
        "signals": signals,
        "timestamp": timestamp,
    }