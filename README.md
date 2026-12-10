# Khmer Voice

A small FastAPI service for generating Khmer speech with the Khmer Microsoft Edge neural voices.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open `http://localhost:8000`. Interactive API docs are at `/docs`.

## Endpoints

- `GET /` — service status page with an audio sample player.
- `GET /ping` — JSON health check and supported voices.
- `GET /test?voice=km-KH-SreymomNeural` — generate a short Khmer sample as MP3. Use `km-KH-PisethNeural` for the other voice.
- `POST /speak` — generate MP3 speech from text. JSON body: `{"text":"សួស្តី","voice":"km-KH-SreymomNeural"}`.

## Deploy to Render

Create a new Render Blueprint from this repository. `render.yaml` defines the web service and `/ping` health check. Speech generation needs network access to the Edge TTS speech service at runtime.

The service sends text to that speech provider for synthesis. Keep requests free of confidential information.
