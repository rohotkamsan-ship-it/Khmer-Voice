from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="Khmer Whisper", version="1.0.0")
MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
MAX_AUDIO_BYTES = 25 * 1024 * 1024
TRANSLATE_URL = "https://translate.googleapis.com/translate_a/t"
_model = None
_model_lock = Lock()


def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("WHISPER_API_KEY", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Whisper API key is not configured.")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid Whisper API key.")


@app.get("/ping")
async def ping() -> dict[str, object]:
    return {"ok": True, "service": "khmer-whisper", "model": MODEL_NAME}


def load_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from faster_whisper import WhisperModel

                cache_dir = os.getenv("HF_HOME", "/tmp/huggingface")
                _model = WhisperModel(
                    MODEL_NAME,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=2,
                    download_root=cache_dir,
                )
    return _model


def transcribe_file(path: str) -> dict[str, object]:
    model = load_model()
    segments, info = model.transcribe(
        path,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    result = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        result.append({
            "start": max(0.0, float(segment.start)),
            "end": max(float(segment.start), float(segment.end)),
            "text": text,
        })
    if not result:
        raise HTTPException(status_code=422, detail="No speech was detected in this audio chunk.")
    return {
        "language": info.language,
        "language_probability": float(info.language_probability),
        "segments": result,
    }


@app.post("/transcribe", dependencies=[Depends(require_key)])
async def transcribe(file: UploadFile = File(...)) -> dict[str, object]:
    suffix = Path(file.filename or "audio.mp3").suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}:
        suffix = ".mp3"
    path = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(prefix="whisper-", suffix=suffix, delete=False) as stream:
            path = stream.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Audio chunk exceeds 25 MB.")
                stream.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Audio chunk is empty.")
        return await run_in_threadpool(transcribe_file, path)
    finally:
        await file.close()
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass


class TranslateRequest(BaseModel):
    texts: list[str]


def _google_translate_request(texts: list[str]) -> list[str]:
    params = [("client", "dict-chrome-ex"), ("sl", "auto"), ("tl", "km")]
    params.extend(("q", text) for text in texts)
    url = TRANSLATE_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        method="GET",
    )
    transient = {429, 500, 502, 503, 504}
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, list) or len(payload) != len(texts):
                raise RuntimeError("Translation service returned an unexpected response.")
            translations = []
            for item in payload:
                translated = item[0] if isinstance(item, list) and item else ""
                if not isinstance(translated, str):
                    raise RuntimeError("Translation service returned invalid text.")
                translations.append(translated.strip())
            return translations
        except urllib.error.HTTPError as exc:
            if exc.code in transient and attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise HTTPException(status_code=502, detail=f"Translation service returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise HTTPException(status_code=502, detail="Translation service is temporarily unavailable.") from exc
    raise HTTPException(status_code=502, detail="Translation service is temporarily unavailable.")


def translate_batch(texts: list[str]) -> list[str]:
    groups: list[list[str]] = []
    current: list[str] = []
    for text in texts:
        candidate = current + [text]
        params = [("client", "dict-chrome-ex"), ("sl", "auto"), ("tl", "km")]
        params.extend(("q", item) for item in candidate)
        if current and len(TRANSLATE_URL) + 1 + len(urllib.parse.urlencode(params)) > 6500:
            groups.append(current)
            current = [text]
        else:
            current = candidate
    if current:
        groups.append(current)

    translations: list[str] = []
    for group in groups:
        params = [("client", "dict-chrome-ex"), ("sl", "auto"), ("tl", "km"), ("q", group[0])]
        if len(TRANSLATE_URL) + 1 + len(urllib.parse.urlencode(params)) > 6500:
            raise HTTPException(status_code=413, detail="A subtitle line is too long to translate in one request.")
        translations.extend(_google_translate_request(group))
    return translations

@app.post("/translate", dependencies=[Depends(require_key)])
async def translate(request: TranslateRequest) -> dict[str, object]:
    if not request.texts or len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Send between 1 and 100 subtitle lines per request.")
    if any(not text.strip() or len(text) > 4000 for text in request.texts):
        raise HTTPException(status_code=400, detail="Subtitle text is empty or too long.")
    translated = await run_in_threadpool(translate_batch, request.texts)
    return {"translations": translated}
