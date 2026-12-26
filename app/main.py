import asyncio
import hashlib
import hmac
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import edge_tts
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Multilingual TTS API", version="2.2.0")

API_KEY = os.getenv("TTS_API_KEY", "").strip()
TMP_DIR = Path(tempfile.gettempdir()) / "tts_studio_cache"
TMP_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).parent / "static"

_VOICES_CACHE: dict[str, Any] = {"expires_at": 0.0, "data": None}
_VOICES_TTL_SECONDS = 3600.0
_SYNTH_SEMAPHORE = asyncio.Semaphore(1)
_MAX_CHUNK_CHARS = 2400
_MAX_CACHE_FILES = 120


def fmt_pct(value: int) -> str:
    return f"{value:+d}%"


def fmt_hz(value: int) -> str:
    return f"{value:+d}Hz"


def parse_signed_number(value: Union[int, float, str], *, min_v: int, max_v: int, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} không hợp lệ")
    if isinstance(value, (int, float)):
        num = int(round(value))
    elif isinstance(value, str):
        cleaned = value.strip().lower()
        cleaned = re.sub(r"(%|hz)$", "", cleaned).strip()
        if not cleaned:
            raise ValueError(f"{field_name} rỗng")
        num = int(round(float(cleaned)))
    else:
        raise ValueError(f"{field_name} không hỗ trợ kiểu dữ liệu này")

    if num < min_v or num > max_v:
        raise ValueError(f"{field_name} phải nằm trong khoảng [{min_v}, {max_v}]")
    return num


@dataclass(frozen=True)
class VoicePreset:
    label: str
    voice: str
    rate: int = 0
    pitch: int = 0
    volume: int = 0
    comma_ms: int = 300
    period_ms: int = 650


VOICE_PRESETS: dict[str, VoicePreset] = {
    "normal": VoicePreset("Bình thường", "vi-VN-HoaiMyNeural", 0, 0, 0, 300, 650),
    "story": VoicePreset("Kể chuyện", "vi-VN-HoaiMyNeural", -6, 3, 0, 450, 900),
    "narration": VoicePreset("Thuyết minh", "vi-VN-NamMinhNeural", -2, -4, 5, 350, 750),
    "news": VoicePreset("Bản tin", "vi-VN-NamMinhNeural", 8, -2, 0, 200, 500),
    "en_aria": VoicePreset("EN Aria", "en-US-AriaNeural", 0, 0, 0, 250, 550),
    "en_andrew": VoicePreset("EN Podcast", "en-US-AndrewMultilingualNeural", 0, -2, 0, 300, 650),
}


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=15000)
    preset: Optional[str] = None
    voice: str = "vi-VN-HoaiMyNeural"
    rate: Union[int, float, str] = 0
    pitch: Union[int, float, str] = 0
    volume: Union[int, float, str] = 0
    comma_ms: int = Field(default=300, ge=0, le=1500)
    period_ms: int = Field(default=650, ge=0, le=2500)

    @field_validator("rate")
    @classmethod
    def validate_rate(cls, v: Union[int, float, str]) -> int:
        return parse_signed_number(v, min_v=-50, max_v=100, field_name="rate")

    @field_validator("pitch")
    @classmethod
    def validate_pitch(cls, v: Union[int, float, str]) -> int:
        return parse_signed_number(v, min_v=-50, max_v=50, field_name="pitch")

    @field_validator("volume")
    @classmethod
    def validate_volume(cls, v: Union[int, float, str]) -> int:
        return parse_signed_number(v, min_v=-50, max_v=50, field_name="volume")


def verify_api_key(header_key: Optional[str], query_key: Optional[str]) -> None:
    provided = (header_key or query_key or "").strip()
    if not API_KEY or not hmac.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="API Key không hợp lệ")


def apply_pauses(text: str, comma_ms: int, period_ms: int) -> str:
    out = text.strip()
    if comma_ms >= 450:
        out = re.sub(r",\s*", ",\n", out)
    if period_ms >= 900:
        out = re.sub(r"\.\s*", ".\n\n", out)
    elif period_ms >= 650:
        out = re.sub(r"\.\s*", ".\n", out)
    return out


def resolve_params(
    *,
    text: str,
    preset: Optional[str],
    voice: str,
    rate: int,
    pitch: int,
    volume: int,
    comma_ms: int = 300,
    period_ms: int = 650,
) -> tuple[str, dict[str, str]]:
    clean_text = text.strip()
    if not clean_text:
        raise HTTPException(status_code=422, detail="Nội dung văn bản không được để trống")

    preset_cfg = VOICE_PRESETS.get(preset or "")
    final_voice = (voice or "").strip() or (preset_cfg.voice if preset_cfg else "vi-VN-HoaiMyNeural")

    final_rate = preset_cfg.rate if (preset_cfg and rate == 0) else rate
    final_pitch = preset_cfg.pitch if (preset_cfg and pitch == 0) else pitch
    final_volume = preset_cfg.volume if (preset_cfg and volume == 0) else volume

    paused_text = apply_pauses(clean_text, comma_ms, period_ms)
    edge_kwargs = {
        "voice": final_voice,
        "rate": fmt_pct(final_rate),
        "pitch": fmt_hz(final_pitch),
        "volume": fmt_pct(final_volume),
    }
    return paused_text, edge_kwargs


def split_text_chunks(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"(?<=[.!?\n])\s+", text)
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(part), max_chars):
                chunks.append(part[i : i + max_chars])
            continue
        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks or [text]


def cleanup_temp_files(max_age_seconds: int = 3600) -> None:
    now = time.time()
    files = list(TMP_DIR.glob("tts_*.mp3"))
    for file_path in files:
        try:
            if now - file_path.stat().st_mtime > max_age_seconds:
                file_path.unlink(missing_ok=True)
        except OSError:
            pass

    remaining = sorted(TMP_DIR.glob("tts_*.mp3"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    if len(remaining) > _MAX_CACHE_FILES:
        for old_file in remaining[: len(remaining) - _MAX_CACHE_FILES]:
            old_file.unlink(missing_ok=True)


async def _synth_single_chunk(text: str, edge_kwargs: dict[str, str], target_path: Path) -> None:
    delays = (0.6, 1.6, 3.2)
    last_exc: Optional[Exception] = None
    for attempt in range(len(delays) + 1):
        tmp_write = TMP_DIR / f"tmp_{target_path.stem}_{os.getpid()}_{attempt}.mp3"
        try:
            communicate = edge_tts.Communicate(
                text,
                voice=edge_kwargs["voice"],
                rate=edge_kwargs["rate"],
                pitch=edge_kwargs["pitch"],
                volume=edge_kwargs["volume"],
            )
            await asyncio.wait_for(communicate.save(str(tmp_write)), timeout=45.0)
            if not tmp_write.exists() or tmp_write.stat().st_size == 0:
                raise RuntimeError("File MP3 rỗng từ Edge TTS")
            os.replace(tmp_write, target_path)
            return
        except Exception as exc:
            last_exc = exc
            tmp_write.unlink(missing_ok=True)
            if attempt < len(delays):
                await asyncio.sleep(delays[attempt])
    raise HTTPException(status_code=503, detail=f"Edge TTS tạm bận sau khi thử lại: {last_exc}")


async def synthesize_to_file(text: str, edge_kwargs: dict[str, str]) -> Path:
    chunks = split_text_chunks(text)
    digest = hashlib.sha256(
        f"{edge_kwargs['voice']}|{edge_kwargs['rate']}|{edge_kwargs['pitch']}|{edge_kwargs['volume']}|{'||'.join(chunks)}".encode("utf-8")
    ).hexdigest()[:20]
    out_path = TMP_DIR / f"tts_{digest}.mp3"

    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    async with _SYNTH_SEMAPHORE:
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        if len(chunks) == 1:
            await _synth_single_chunk(chunks[0], edge_kwargs, out_path)
            return out_path

        part_paths: list[Path] = []
        merged_tmp = TMP_DIR / f"merged_{digest}_{os.getpid()}.mp3"
        try:
            for idx, chunk in enumerate(chunks):
                part_file = TMP_DIR / f"part_{digest}_{idx}_{os.getpid()}.mp3"
                await _synth_single_chunk(chunk, edge_kwargs, part_file)
                part_paths.append(part_file)

            with open(merged_tmp, "wb") as dst:
                for part_file in part_paths:
                    with open(part_file, "rb") as src:
                        shutil.copyfileobj(src, dst)
            os.replace(merged_tmp, out_path)
        finally:
            merged_tmp.unlink(missing_ok=True)
            for part_file in part_paths:
                part_file.unlink(missing_ok=True)

    return out_path


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-Id"] = req_id
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/meta")
async def meta() -> dict[str, Any]:
    return {
        "max_chars": 15000,
        "chunk_chars": _MAX_CHUNK_CHARS,
        "presets": {
            k: {
                "label": p.label,
                "voice": p.voice,
                "rate": p.rate,
                "pitch": p.pitch,
                "volume": p.volume,
                "comma_ms": p.comma_ms,
                "period_ms": p.period_ms,
            }
            for k, p in VOICE_PRESETS.items()
        },
    }


@app.get("/favicon.png")
@app.get("/favicon.ico")
async def favicon():
    icon_path = STATIC_DIR / "favicon.png"
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.get("/voices")
async def list_voices(locale: Optional[str] = Query(default=None)) -> dict[str, Any]:
    now = time.time()
    if _VOICES_CACHE["data"] is None or now >= _VOICES_CACHE["expires_at"]:
        try:
            voices = await edge_tts.list_voices()
        except Exception as exc:
            if _VOICES_CACHE["data"] is not None:
                voices = _VOICES_CACHE["data"]
            else:
                raise HTTPException(status_code=503, detail=f"Không tải được danh sách giọng: {exc}") from exc
        else:
            _VOICES_CACHE["data"] = voices
            _VOICES_CACHE["expires_at"] = now + _VOICES_TTL_SECONDS

    voices = _VOICES_CACHE["data"] or []
    if locale:
        prefix = locale.strip().lower()
        voices = [v for v in voices if str(v.get("Locale", "")).lower().startswith(prefix)]

    presets_out = {
        key: {
            "label": p.label,
            "voice": p.voice,
            "rate": p.rate,
            "pitch": p.pitch,
            "volume": p.volume,
            "comma_ms": p.comma_ms,
            "period_ms": p.period_ms,
        }
        for key, p in VOICE_PRESETS.items()
    }
    return {"presets": presets_out, "voices": voices}


@app.post("/tts")
async def tts_post(
    req: TTSRequest,
    background_tasks: BackgroundTasks,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    api_key: Optional[str] = Query(default=None),
) -> FileResponse:
    verify_api_key(x_api_key, api_key)
    clean_text, edge_kwargs = resolve_params(
        text=req.text,
        preset=req.preset,
        voice=req.voice,
        rate=req.rate,
        pitch=req.pitch,
        volume=req.volume,
        comma_ms=req.comma_ms,
        period_ms=req.period_ms,
    )
    out_path = await synthesize_to_file(clean_text, edge_kwargs)
    background_tasks.add_task(cleanup_temp_files)
    return FileResponse(out_path, media_type="audio/mpeg", filename="tts_output.mp3")


@app.get("/tts")
async def tts_get(
    background_tasks: BackgroundTasks,
    text: str = Query(..., min_length=1, max_length=4000),
    preset: Optional[str] = Query(default=None),
    voice: str = Query(default="vi-VN-HoaiMyNeural"),
    rate: Union[int, str] = Query(default=0),
    pitch: Union[int, str] = Query(default=0),
    volume: Union[int, str] = Query(default=0),
    comma_ms: int = Query(default=300, ge=0, le=1500),
    period_ms: int = Query(default=650, ge=0, le=2500),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    api_key: Optional[str] = Query(default=None),
) -> FileResponse:
    verify_api_key(x_api_key, api_key)
    try:
        r_int = parse_signed_number(rate, min_v=-50, max_v=100, field_name="rate")
        p_int = parse_signed_number(pitch, min_v=-50, max_v=50, field_name="pitch")
        v_int = parse_signed_number(volume, min_v=-50, max_v=50, field_name="volume")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    clean_text, edge_kwargs = resolve_params(
        text=text,
        preset=preset,
        voice=voice,
        rate=r_int,
        pitch=p_int,
        volume=v_int,
        comma_ms=comma_ms,
        period_ms=period_ms,
    )
    out_path = await synthesize_to_file(clean_text, edge_kwargs)
    background_tasks.add_task(cleanup_temp_files)
    return FileResponse(out_path, media_type="audio/mpeg", filename="tts_output.mp3")


@app.get("/")
async def index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html; charset=utf-8")
    return JSONResponse({"message": "TTS API is running"})


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
