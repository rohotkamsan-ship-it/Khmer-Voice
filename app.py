import asyncio
import logging
import time
from typing import Literal
from uuid import UUID

import edge_tts
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

app = FastAPI(title="Khmer Voice", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
logger = logging.getLogger("uvicorn.error")

# A browser's random installation ID is held only while its heartbeat is recent.
ACTIVE_CLIENT_TTL_SECONDS = 90
active_clients: dict[UUID, float] = {}
active_clients_lock = asyncio.Lock()


def prune_active_clients(now: float) -> int:
    expired = [
        client_id
        for client_id, last_seen in active_clients.items()
        if now - last_seen > ACTIVE_CLIENT_TTL_SECONDS
    ]
    for client_id in expired:
        active_clients.pop(client_id, None)
    return len(active_clients)

VOICES = ["km-KH-SreymomNeural", "km-KH-PisethNeural"]
DEFAULT_TEXT = "សួស្តី! សូមស្វាគមន៍មកកាន់សេវាបង្កើតសំឡេងខ្មែរ។"
SYNTHESIS_ATTEMPTS = 3


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    voice: Literal["km-KH-SreymomNeural", "km-KH-PisethNeural"] = VOICES[0]
    rate: int = Field(default=0, ge=-20, le=20)
    pitch: int = Field(default=0, ge=-10, le=10)


class ActiveClientHeartbeat(BaseModel):
    client_id: UUID


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    return """<!doctype html>
<html lang="km"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Khmer Voice</title>
<body style="font:16px system-ui;max-width:680px;margin:12vh auto;padding:0 24px;color:#1d2939">
<h1>Khmer Voice service is running</h1>
<p>សេវាបង្កើតសំឡេងខ្មែរកំពុងដំណើរការ។</p>
<p>Use <code>/ping</code> to check available voices, or <code>/test</code> to hear a sample.</p>
<audio controls src="/test"></audio>
</body></html>"""


@app.get("/ping")
async def ping() -> dict[str, object]:
    return {"ok": True, "voices": VOICES}


@app.post("/active/heartbeat")
async def active_heartbeat(heartbeat: ActiveClientHeartbeat) -> dict[str, object]:
    now = time.monotonic()
    async with active_clients_lock:
        active_clients[heartbeat.client_id] = now
        count = prune_active_clients(now)
    return {"ok": True, "active_devices": count}


async def synthesize(text: str, voice: str, rate: int = 0, pitch: int = 0) -> bytes:
    for attempt in range(1, SYNTHESIS_ATTEMPTS + 1):
        try:
            communicator = edge_tts.Communicate(
                text, voice, rate=f"{rate:+d}%", pitch=f"{pitch:+d}Hz"
            )
            chunks = []
            async for chunk in communicator.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            audio = b"".join(chunks)
            if not audio:
                raise RuntimeError("The speech provider returned no audio")
            return audio
        except Exception as exc:
            if attempt < SYNTHESIS_ATTEMPTS:
                delay = 1.5 * (2 ** (attempt - 1))
                logger.warning(
                    "Edge TTS attempt %s/%s failed for %s: %s; retrying in %.1fs",
                    attempt, SYNTHESIS_ATTEMPTS, voice, exc, delay,
                )
                await asyncio.sleep(delay)
                continue
            logger.exception(
                "Edge TTS failed for %s after %s attempts",
                voice, SYNTHESIS_ATTEMPTS,
            )
            raise HTTPException(
                status_code=502,
                detail="Speech synthesis failed. Try again later.",
            ) from exc


@app.get("/test")
async def test(
    voice: Literal["km-KH-SreymomNeural", "km-KH-PisethNeural"] = Query(VOICES[0]),
) -> Response:
    audio = await synthesize(DEFAULT_TEXT, voice)
    return Response(audio, media_type="audio/mpeg", headers={"Content-Disposition": 'inline; filename="khmer-voice-test.mp3"'})


@app.post("/speak")
async def speak(request: SpeakRequest) -> Response:
    audio = await synthesize(request.text.strip(), request.voice, request.rate, request.pitch)
    return Response(audio, media_type="audio/mpeg", headers={"Content-Disposition": 'inline; filename="khmer-voice.mp3"'})
