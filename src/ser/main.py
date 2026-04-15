"""FastAPI app: upload session, WebSocket stream, demo static files."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ser.audio_sim import iter_realtime_chunks
from ser.config import Settings, get_settings
from ser.pipeline import PipelineResources, SessionPipeline
from ser.preprocess import decode_upload_bytes, peak_normalize
from ser.schemas import SessionCreated

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static" / "demo"


async def _ws_send_json(ws: WebSocket, payload: dict) -> bool:
    """Send JSON; return False if the client disconnected or the socket is already closed."""
    try:
        await ws.send_json(payload)
        return True
    except WebSocketDisconnect:
        return False
    except RuntimeError as e:
        msg = str(e).lower()
        if "close" in msg and "send" in msg:
            return False
        raise


@dataclass
class SessionData:
    audio: np.ndarray
    sample_rate: int
    created: float


class AppState:
    def __init__(self) -> None:
        self.settings: Settings = get_settings()
        self.sessions: dict[str, SessionData] = {}
        self.resources: PipelineResources | None = None
        self.load_error: str | None = None
        self.wlk_engine: Any = None
        self.wlk_engine_error: str | None = None


state = AppState()


def _parse_stream_start(first: dict, settings: Settings) -> tuple[float, float, bool, bool]:
    def _flt(key: str, default: float) -> float:
        v = first.get(key)
        if v is None:
            return default
        return float(v)

    window_sec = _flt("window_sec", settings.window_sec)
    hop_sec = _flt("hop_sec", settings.hop_sec)
    window_sec = max(0.5, min(60.0, window_sec))
    hop_sec = max(0.1, min(30.0, hop_sec))
    hop_sec = min(hop_sec, window_sec)
    v_msp = first.get("enable_msp_dim")
    if v_msp is None:
        enable_msp_dim = bool(settings.enable_msp_baseline)
    else:
        enable_msp_dim = bool(v_msp)
    v_stt = first.get("enable_stt")
    enable_stt = True if v_stt is None else bool(v_stt)
    return window_sec, hop_sec, enable_msp_dim, enable_stt


def _build_resources(settings: Settings) -> PipelineResources:
    from ser.models.meralion import MERaLiONSER
    from ser.models.msp_dim import MSPDimBaseline

    meralion = MERaLiONSER(settings.meralion_model_id)
    msp = None
    if settings.enable_msp_baseline:
        try:
            msp = MSPDimBaseline(settings.msp_model_id)
        except Exception as e:
            logger.warning("MSP baseline disabled (load failed): %s", e)
    return PipelineResources(settings=settings, meralion=meralion, msp=msp)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = state.settings
    state.wlk_engine = None
    state.wlk_engine_error = None
    try:
        from ser.jit_env import ensure_jit_python_headers

        ensure_jit_python_headers()

        from ser.cuda_ld_path import prepend_nvidia_pip_to_ld_library_path

        prepended = prepend_nvidia_pip_to_ld_library_path()
        if prepended:
            logger.info("GPU libs: prepended to LD_LIBRARY_PATH: %s", prepended)

        logger.info("Loading SER models and WhisperLiveKit (may take a while)...")
        state.resources = await asyncio.to_thread(_build_resources, settings)
        state.load_error = None
        logger.info("Models ready.")
        from ser.asr.wlk_stream import try_build_wlk_engine

        def _load_wlk() -> tuple[Any, str | None]:
            return try_build_wlk_engine(
                model_size=settings.wlk_model_size,
                language=settings.wlk_language,
            )

        eng, werr = await asyncio.to_thread(_load_wlk)
        state.wlk_engine = eng
        state.wlk_engine_error = werr
        if eng is not None:
            logger.info(
                "WhisperLiveKit engine ready (model=%s, lan=%s)",
                settings.wlk_model_size,
                settings.wlk_language,
            )
        else:
            logger.warning("WhisperLiveKit engine not loaded (STT will be unavailable): %s", werr)
    except Exception as e:
        state.load_error = str(e)
        logger.exception("Model load failed: %s", e)
    yield
    state.resources = None
    state.wlk_engine = None
    state.wlk_engine_error = None


app = FastAPI(title="SER streaming demo", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    msp_loaded = state.resources is not None and state.resources.msp is not None
    return {
        "ok": state.resources is not None,
        "error": state.load_error,
        "meralion_model_id": state.settings.meralion_model_id,
        "msp_baseline_enabled": state.settings.enable_msp_baseline,
        "msp_baseline_loaded": msp_loaded,
        "stream_wall_clock": state.settings.stream_wall_clock,
        "wlk_model_size": state.settings.wlk_model_size,
        "wlk_language": state.settings.wlk_language,
        "wlk_engine_loaded": state.wlk_engine is not None,
        "wlk_engine_error": state.wlk_engine_error,
    }


@app.post("/api/sessions", response_model=SessionCreated)
async def create_session(file: UploadFile = File(...)) -> SessionCreated:
    settings = state.settings
    suffix = Path(file.filename or "upload.wav").suffix or ".wav"
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    try:
        audio, sr = await asyncio.to_thread(decode_upload_bytes, raw, settings.sample_rate, suffix)
    except Exception as e:
        raise HTTPException(400, f"decode failed: {e}") from e
    audio = peak_normalize(audio)
    sid = str(uuid.uuid4())
    state.sessions[sid] = SessionData(audio=audio, sample_rate=int(sr), created=time.time())
    dur = float(len(audio) / sr)
    return SessionCreated(
        session_id=sid,
        duration_sec=dur,
        sample_rate=int(sr),
        num_samples=int(len(audio)),
    )


@app.websocket("/ws/stream/{session_id}")
async def ws_stream(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    if state.resources is None:
        await websocket.send_json(
            {"type": "error", "message": state.load_error or "models not loaded"},
        )
        await websocket.close()
        return
    sess = state.sessions.get(session_id)
    if sess is None:
        await websocket.send_json({"type": "error", "message": "unknown session"})
        await websocket.close()
        return

    try:
        first = await websocket.receive_json()
    except WebSocketDisconnect:
        return
    if first.get("type") != "start":
        await websocket.send_json({"type": "error", "message": "expected {type:start}"})
        await websocket.close()
        return

    settings = state.settings
    window_sec, hop_sec, enable_msp_dim, enable_stt_req = _parse_stream_start(
        first,
        settings,
    )
    msp_loaded = state.resources.msp is not None
    if enable_msp_dim and not msp_loaded:
        enable_msp_dim = False

    stt_pcm = bool(enable_stt_req and state.wlk_engine is not None)
    pcm_queue: asyncio.Queue[bytes | None] | None = asyncio.Queue() if stt_pcm else None

    if not enable_stt_req:
        stt_mode = "off"
    elif state.wlk_engine is not None:
        stt_mode = "wlk"
    else:
        stt_mode = "unavailable"

    pipeline = SessionPipeline(
        state.resources,
        window_sec=window_sec,
        hop_sec=hop_sec,
        enable_msp_dim=enable_msp_dim,
    )
    await websocket.send_json(
        {
            "type": "started",
            "session_id": session_id,
            "window_sec": window_sec,
            "hop_sec": hop_sec,
            "enable_msp_dim": enable_msp_dim,
            "msp_dim_loaded": msp_loaded,
            "enable_stt": enable_stt_req,
            "stt_mode": stt_mode,
        },
    )

    stream_done = asyncio.Event()
    stt_finished = asyncio.Event()

    async def feed_audio() -> None:
        client_gone = False
        from ser.asr.wlk_stream import float_mono_to_pcm16_bytes

        try:
            async for chunk in iter_realtime_chunks(
                sess.audio,
                sess.sample_rate,
                settings.chunk_ms,
                wall_clock=settings.stream_wall_clock,
            ):
                events = await asyncio.to_thread(pipeline.append_chunk, chunk)
                if stt_pcm and pcm_queue is not None and not client_gone:
                    await pcm_queue.put(float_mono_to_pcm16_bytes(chunk))
                for ev in events:
                    if not await _ws_send_json(websocket, ev):
                        client_gone = True
                        break
                if client_gone:
                    break
            if not client_gone:
                tail_events = await asyncio.to_thread(pipeline.flush_tail)
                for ev in tail_events:
                    if not await _ws_send_json(websocket, ev):
                        client_gone = True
                        break
        finally:
            if pcm_queue is not None:
                try:
                    await pcm_queue.put(None)
                except Exception:
                    pass
            stream_done.set()
        await stt_finished.wait()
        if not client_gone:
            await _ws_send_json(websocket, {"type": "done", "session_id": session_id})

    async def stt_stream() -> None:
        try:
            if not enable_stt_req:
                await stream_done.wait()
                return
            if state.wlk_engine is None:
                await stream_done.wait()
                err = state.wlk_engine_error or "WhisperLiveKit 엔진이 로드되지 않았습니다."
                await _ws_send_json(
                    websocket,
                    {"type": "transcript_error", "message": err},
                )
                return

            from ser.asr.wlk_stream import run_wlk_pcm_session

            def _audio_duration_cb() -> float:
                return float(pipeline.ring.total_written / sess.sample_rate)

            async def _send_t(msg: dict) -> bool:
                return await _ws_send_json(websocket, msg)

            try:
                await run_wlk_pcm_session(
                    pcm_queue=pcm_queue,
                    wlk_engine=state.wlk_engine,
                    language=settings.wlk_language,
                    send_transcript=_send_t,
                    audio_duration_cb=_audio_duration_cb,
                )
            except Exception as e:
                logger.exception("WhisperLiveKit session failed")
                await _ws_send_json(
                    websocket,
                    {"type": "transcript_error", "message": str(e)},
                )
        finally:
            stt_finished.set()

    try:
        await asyncio.gather(feed_audio(), stt_stream())
    except WebSocketDisconnect:
        stream_done.set()
    except Exception as e:
        logger.exception("stream error")
        stream_done.set()
        await _ws_send_json(websocket, {"type": "error", "message": str(e)})


@app.get("/app.js")
def demo_app_js():
    """Serve demo script at root so `/` + `<script src="/app.js">` always works (no /demo mount ambiguity)."""
    path = STATIC_DIR / "app.js"
    if not path.is_file():
        raise HTTPException(404, "app.js missing")
    return FileResponse(path, media_type="application/javascript")


if STATIC_DIR.exists():
    app.mount("/demo", StaticFiles(directory=str(STATIC_DIR), html=True), name="demo")


@app.get("/")
def root():
    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    return JSONResponse(
        {"detail": "demo UI missing", "health": "/health"},
        status_code=503,
    )


def run_dev() -> None:
    import uvicorn

    uvicorn.run(
        "ser.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
