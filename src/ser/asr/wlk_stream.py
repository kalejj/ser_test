"""WhisperLiveKit 스트리밍 STT."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

import numpy as np

logger = logging.getLogger(__name__)

SendJsonFn = Callable[[dict[str, Any]], Awaitable[bool]]


def float_mono_to_pcm16_bytes(chunk: np.ndarray) -> bytes:
    x = np.clip(np.asarray(chunk, dtype=np.float32).ravel(), -1.0, 1.0)
    return (x * 32767.0).astype(np.int16).tobytes()


def try_build_wlk_engine(
    *,
    model_size: str,
    language: str,
) -> tuple[Any | None, str | None]:
    try:
        from whisperlivekit import TranscriptionEngine
        from whisperlivekit.config import WhisperLiveKitConfig
    except ImportError as e:
        logger.warning("WhisperLiveKit import 실패: %s", e)
        return None, f"import_error: {e}"
    try:
        cfg = WhisperLiveKitConfig(
            model_size=model_size,
            lan=language,
            pcm_input=True,
            transcription=True,
            diarization=False,
        )
        engine = TranscriptionEngine(config=cfg)
        return engine, None
    except Exception as e:
        logger.warning("WhisperLiveKit 엔진 초기화 실패: %s", e, exc_info=True)
        return None, str(e)


def front_data_to_text(fd: Any) -> str:
    parts: list[str] = []
    for ln in getattr(fd, "lines", []) or []:
        t = getattr(ln, "text", None) or ""
        if t.strip():
            parts.append(t.strip())
    body = " ".join(parts).strip()
    buf = getattr(fd, "buffer_transcription", "") or ""
    if buf.strip():
        body = (body + " " + buf.strip()).strip() if body else buf.strip()
    return body


async def run_wlk_pcm_session(
    *,
    pcm_queue: asyncio.Queue[bytes | None],
    wlk_engine: Any,
    language: str,
    send_transcript: SendJsonFn,
    audio_duration_cb: Callable[[], float],
) -> None:
    from whisperlivekit import AudioProcessor

    processor = AudioProcessor(transcription_engine=wlk_engine, language=language)
    results_gen = await processor.create_tasks()

    last_text = ""

    async def consume_results() -> None:
        nonlocal last_text
        async for fd in results_gen:
            text = front_data_to_text(fd)
            if not text or text == last_text:
                continue
            last_text = text
            await send_transcript(
                {
                    "type": "transcript",
                    "text": text,
                    "t_audio_sec": float(audio_duration_cb()),
                    "partial": True,
                },
            )

    consumer = asyncio.create_task(consume_results())
    try:
        while True:
            chunk = await pcm_queue.get()
            if chunk is None:
                await processor.process_audio(None)
                break
            await processor.process_audio(chunk)
        await consumer
    except Exception:
        if not consumer.done():
            consumer.cancel()
            try:
                await consumer
            except asyncio.CancelledError:
                pass
        raise
    finally:
        try:
            await processor.cleanup()
        except Exception:
            logger.exception("WhisperLiveKit AudioProcessor cleanup")

    if last_text.strip():
        await send_transcript(
            {
                "type": "transcript",
                "text": last_text.strip(),
                "t_audio_sec": float(audio_duration_cb()),
                "partial": False,
            },
        )
