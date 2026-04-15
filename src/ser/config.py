from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SER_", env_file=".env", extra="ignore")

    sample_rate: int = 16_000
    window_sec: float = 4.0
    # SER·갱신 주기(초). 그래프는 프론트에서 재생 시각과 맞춰 시간축만 부드럽게 늘림.
    hop_sec: float = 1.0
    chunk_ms: float = 50.0
    # True(기본): 청크마다 재생 길이만큼 sleep → 스트리밍 수신 가정. 느리면 이벤트가 재생보다 밀릴 수 있음.
    # False: 전 파일을 최대 속도로 주입(배치 데모).
    stream_wall_clock: bool = True
    meralion_model_id: str = "MERaLiON/MERaLiON-SER-v1"
    # WhisperLiveKit (고정 STT)
    wlk_model_size: str = "medium"
    wlk_language: str = "ko"
    vad_energy_db: float = -35.0
    vad_min_speech_ratio: float = 0.15
    session_ttl_sec: int = 3600
    # audEERING MSP-DIM 기준선 (차원 감정). 실패 시 로그만 남기고 MERaLiON만 사용.
    enable_msp_baseline: bool = True
    msp_model_id: str = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


@lru_cache
def get_settings() -> Settings:
    return Settings()
