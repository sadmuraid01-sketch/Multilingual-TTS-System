"""
Banking & Vietnamese TTS System — FastAPI application entry point.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional
import os
import uuid

import edge_tts
import uvicorn
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.exceptions import BankingTTSException
from app.core.logger import get_logger, setup_logging
from app.modules.announcement.router import router as announcement_router
from app.modules.announcement.service import AnnouncementService
from app.modules.health.router import router as health_router
from app.modules.voice.router import router as voice_router
from app.shared.middleware.cors import add_cors_middleware
from app.shared.middleware.logging_middleware import RequestLoggingMiddleware
from app.shared.middleware.security_headers import SecurityHeadersMiddleware
from app.shared.responses.base import error_response

settings = get_settings()
setup_logging(debug=settings.DEBUG, log_level=settings.LOG_LEVEL)
logger = get_logger(__name__)

# Đọc mật khẩu API Key từ biến môi trường Render
API_SECRET_KEY = os.getenv("TTS_API_KEY", "sk-tts-default-123456")


class TTSRequest(BaseModel):
    text: str
    voice: str = "vi-VN-HoaiMyNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"
    api_key: Optional[str] = None


def verify_api_key(header_key: Optional[str], param_key: Optional[str]) -> None:
    """Kiểm tra API Key từ Header (X-API-Key) hoặc tham số truyền vào."""
    provided_key = header_key or param_key
    if not provided_key or provided_key != API_SECRET_KEY:
        raise HTTPException(
            status_code=401,
            detail="Sai hoặc thiếu API Key! Vui lòng cung cấp api_key hợp lệ.",
        )


def cleanup_file(file_path: str) -> None:
    """Xóa file âm thanh tạm sau khi đã gửi xong cho người dùng."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        logger.warning("Không thể xóa file tạm %s: %s", file_path, e)


async def synthesize_audio(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    output_dir: Path,
    background_tasks: BackgroundTasks,
) -> FileResponse:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập nội dung văn bản (text)")

    out_file = output_dir / f"{uuid.uuid4().hex}.mp3"
    try:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        await communicate.save(str(out_file))
    except Exception as e:
        logger.error("Lỗi tạo giọng nói: %s", e)
        raise HTTPException(status_code=500, detail=f"Lỗi tạo âm thanh: {str(e)}")

    background_tasks.add_task(cleanup_file, str(out_file))
    return FileResponse(path=str(out_file), media_type="audio/mpeg", filename="voice.mp3")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    audio_dir = Path(settings.AUDIO_OUTPUT_DIR)
    audio_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Audio output directory ready: %s", audio_dir.resolve())

    app.state.announcement_service = AnnouncementService(
        audio_dir=audio_dir,
        ttl_seconds=settings.AUDIO_TTL_SECONDS,
    )

    logger.info(
        "🚀 %s v%s started on http://%s:%d",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.HOST,
        settings.PORT,
    )
    yield
    logger.info("🛑 %s shutting down.", settings.APP_NAME)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Vietnamese & Multilingual TTS API",
        version=settings.APP_VERSION,
        description="Secured Text-to-Speech API powered by Microsoft Edge-TTS",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    add_cors_middleware(app, settings)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    _static_dir = Path(__file__).resolve().parent / "static"
    _generated_dir = _static_dir / "generated_audio"
    _generated_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = _static_dir / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    # ── 1. API GET /tts (Dùng test nhanh hoặc câu ngắn) ──────────────────────
    @app.get("/tts")
    async def text_to_speech_get(
        background_tasks: BackgroundTasks,
        text: str,
        voice: str = "vi-VN-HoaiMyNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
        api_key: Optional[str] = Query(None),
        x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    ):
        verify_api_key(x_api_key, api_key)
        return await synthesize_audio(text, voice, rate, pitch, _generated_dir, background_tasks)

    # ── 2. API POST /tts (Gửi JSON cho văn bản dài hàng nghìn chữ) ───────────
    @app.post("/tts")
    async def text_to_speech_post(
        payload: TTSRequest,
        background_tasks: BackgroundTasks,
        x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    ):
        verify_api_key(x_api_key, payload.api_key)
        return await synthesize_audio(
            payload.text, payload.voice, payload.rate, payload.pitch, _generated_dir, background_tasks
        )

    # ── Routers cũ (giữ nguyên để Cron-job ping trang chủ / health) ──────────
    app.include_router(health_router)
    app.include_router(voice_router)
    app.include_router(announcement_router)

    @app.exception_handler(BankingTTSException)
    async def banking_tts_exception_handler(
        request: Request, exc: BankingTTSException
    ) -> JSONResponse:
        logger.error("BankingTTSException [%s]: %s", exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response(code=exc.error_code, message=exc.message),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        message = "; ".join(
            f"{' → '.join(str(loc) for loc in e['loc'])}: {e['msg']}"
            for e in errors
        )
        logger.warning("Request validation failed: %s", message)
        return JSONResponse(
            status_code=422,
            content=error_response(code="VALIDATION_ERROR", message=message),
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content=error_response(
                code="INTERNAL_ERROR",
                message="An unexpected error occurred. Please try again.",
            ),
        )

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
