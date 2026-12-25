import hashlib
import hmac
import os
import tempfile
from pathlib import Path
from typing import Literal, Optional

import edge_tts
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(title="Multilingual TTS API")
API_KEY = os.getenv("TTS_API_KEY", "")

VOICE_PRESETS = {
    "vi_hoaimy_chuan": {"voice": "vi-VN-HoaiMyNeural", "rate": "+0%", "pitch": "+0Hz", "volume": "+0%"},
    "vi_hoaimy_ke_chuyen": {"voice": "vi-VN-HoaiMyNeural", "rate": "-6%", "pitch": "+3Hz", "volume": "+0%"},
    "vi_namminh_ban_tin": {"voice": "vi-VN-NamMinhNeural", "rate": "+8%", "pitch": "-3Hz", "volume": "+0%"},
    "vi_namminh_tram_am": {"voice": "vi-VN-NamMinhNeural", "rate": "-4%", "pitch": "-10Hz", "volume": "+0%"},
    "en_aria_tu_nhien": {"voice": "en-US-AriaNeural", "rate": "+0%", "pitch": "+0Hz", "volume": "+0%"},
    "en_andrew_podcast": {"voice": "en-US-AndrewMultilingualNeural", "rate": "+0%", "pitch": "-2Hz", "volume": "+0%"},
}

class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=15000)
    preset: Optional[str] = None
    voice: str = "vi-VN-HoaiMyNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"
    volume: str = "+0%"

def verify_key(header_key: Optional[str], query_key: Optional[str]) -> None:
    provided = header_key or query_key or ""
    if not API_KEY or not hmac.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API Key")

@app.get("/voices")
async def list_voices(locale: Optional[str] = None):
    voices = await edge_tts.list_voices()
    if locale:
        voices = [v for v in voices if v.get("Locale", "").lower().startswith(locale.lower())]
    return {"presets": VOICE_PRESETS, "voices": voices}

@app.post("/tts")
async def synthesize(
    req: TTSRequest,
    background_tasks: BackgroundTasks,
    x_api_key: Optional[str] = Header(default=None),
    api_key: Optional[str] = Query(default=None),
):
    verify_key(x_api_key, api_key)
    cfg = VOICE_PRESETS.get(req.preset or "", {})
    voice = cfg.get("voice", req.voice)
    rate = req.rate if req.rate != "+0%" else cfg.get("rate", "+0%")
    pitch = req.pitch if req.pitch != "+0Hz" else cfg.get("pitch", "+0Hz")
    volume = req.volume if req.volume != "+0%" else cfg.get("volume", "+0%")

    digest = hashlib.sha256(f"{voice}|{rate}|{pitch}|{volume}|{req.text}".encode()).hexdigest()[:16]
    tmp_path = Path(tempfile.gettempdir()) / f"tts_{digest}.mp3"

    communicate = edge_tts.Communicate(req.text, voice=voice, rate=rate, pitch=pitch, volume=volume)
    await communicate.save(str(tmp_path))
    background_tasks.add_task(lambda p: p.unlink(missing_ok=True), tmp_path)
    return FileResponse(tmp_path, media_type="audio/mpeg", filename=f"{digest}.mp3")

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
