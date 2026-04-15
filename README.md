# ser-test — 실시간 단일 화자 감정 파이프라인 데모

업로드한 음성을 청크로 주입해 처리합니다. **SER**(MERaLiON·MSP)과 **STT**([WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) 증분 전사)는 서로 다른 asyncio 태스크로 동작합니다. 데모에서 STT를 끄면(`enable_stt: false`) 전사 태스크는 돌지 않습니다.

SER hop은 데모에서 **윈도우·hop(초)** 를 지정하거나 서버 기본(`SER_WINDOW_SEC`, `SER_HOP_SEC`)을 씁니다. 융합/규칙 `state` 레이어는 파이프라인에서 제거되었습니다. 벽시계 스트림은 `SER_STREAM_WALL_CLOCK=true`, 빠른 일괄은 `false`.

**한국어 음성**: MERaLiON 카드상 학습은 영·중·말레이어·타밀 등 중심이라, 한국어는 **도메인 밖(out-of-domain)** 에 가깝게 보는 것이 맞습니다. 체감 품질은 한국어 전용 SER/추가 데이터로 튜닝하지 않는 한 제한적일 수 있습니다.

## 요구 사항

- Python **3.11** (루트 `.python-version`과 맞춤)
- [uv](https://github.com/astral-sh/uv) — 이 저장소는 **`python-preference = only-managed`** 로 **uv가 내려받는 standalone CPython**만 쓰게 되어 있습니다. `uv sync` 시 필요하면 Python이 자동 설치되며, **Triton JIT용 `Python.h`도 이 트리에 포함**되어 시스템 `python3-dev` 없이 동작하는 것이 목표입니다.
- GPU 권장(CUDA). CPU도 동작하나 느립니다.
- MP3 등 일부 포맷은 시스템에 **ffmpeg** 가 있으면 `librosa` 경로로 디코드됩니다.
- **MERaLiON-SER-v1** HF 커스텀 모델은 `omegaconf`, `peft`가 필요합니다(이미 `uv sync` 의존성에 포함).
- **WhisperLiveKit**은 기본 의존성에 포함됩니다. 엔진 로드 실패 시 STT만 비활성화되고 SER는 동작합니다.
- **Linux GPU (faster-whisper / cuBLAS):** `nvidia-cublas-cu12`를 의존성에 포함했고, 기동 시 `site-packages` 아래 NVIDIA `lib` 경로를 **`LD_LIBRARY_PATH` 앞에 자동으로 붙입니다.** 그래도 `libcudnn` 등이 없다는 오류가 나면 `uv add nvidia-cudnn-cu12` 등을 검토하세요.

## 설치·실행

```bash
cd ser_test   # 또는 클론한 디렉터리
# 예전에 시스템 Python으로 만든 .venv라면 한 번 지우고 다시 맞추는 것을 권장합니다.
# rm -rf .venv
uv sync
uv run uvicorn ser.main:app --host 0.0.0.0 --port 8000
```

브라우저에서 `http://localhost:8000/` (데모 UI) 또는 `http://localhost:8000/health` 를 엽니다. `/health` 에는 `wlk_engine_loaded`, `wlk_engine_error`, `wlk_model_size`, `wlk_language` 등이 포함됩니다.

개발용 리로드:

```bash
uv run serve-ser
```

## 환경 변수 (선택)

| 변수 | 설명 |
|------|------|
| `SER_WINDOW_SEC` / `SER_HOP_SEC` | 슬라이딩 윈도우 (기본 4 / 1) |
| `SER_CHUNK_MS` | 시뮬 스트림 청크 길이 ms (기본 50) |
| `SER_ENABLE_MSP_BASELINE` | 기본 `true` — [audEERING wav2vec2 MSP-DIM](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) 로드 시 hop JSON에 `msp_valence` 등 포함. 로드 실패 시 경고만 하고 MERaLiON만 사용. |
| `SER_WLK_MODEL_SIZE` | WhisperLiveKit Whisper 모델 크기(기본 `base`). |
| `SER_WLK_LANGUAGE` | 전사 언어 코드(기본 `ko`). |

MERaLiON·MSP와 **동시에 큰 Whisper 모델**을 올리면 VRAM이 빠듯할 수 있습니다. 가능하면 **작은 모델**(`SER_WLK_MODEL_SIZE=base` 등) 또는 WhisperLiveKit 문서의 CPU/CUDA extra(`cu129`, `cpu` 등)를 검토하세요. [WhisperLiveKit 저장소](https://github.com/QuentinFuxa/WhisperLiveKit) 안내를 따릅니다.

## 테스트

```bash
uv run pytest -q
```

## 라이선스

사용 모델(Hugging Face) 각각의 라이선스를 따릅니다.
