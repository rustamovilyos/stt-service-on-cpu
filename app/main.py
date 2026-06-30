import os
import uuid
import time
import tempfile
import asyncio
import logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import ffmpeg
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from pydantic import BaseModel
from faster_whisper import WhisperModel
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────────────
MODELS_DIR    = os.getenv("MODELS_DIR",    "/app/models")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "medium")     # yaxshiroq sifat uchun
DEVICE        = os.getenv("DEVICE",        "cpu")
COMPUTE_TYPE  = os.getenv("COMPUTE_TYPE",  "int8")
CPU_THREADS   = int(os.getenv("CPU_THREADS",   "8"))    # har bir model instance uchun
POOL_SIZE     = int(os.getenv("POOL_SIZE",     "2"))    # nechta parallel model instance
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "6"))  # umumiy parallel request limit

SUPPORTED_LANGS = {"ru", "en", "uz", "auto"}

# ── Model pool: bir nechta instance, navbat bilan ulashiladi ────────────────
_model_pool: list[WhisperModel] = []
_pool_queue: Optional[asyncio.Queue] = None
_request_semaphore: Optional[asyncio.Semaphore] = None
_executor: Optional[ThreadPoolExecutor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model_pool, _pool_queue, _request_semaphore, _executor

    model_path = os.getenv("MODEL_PATH", DEFAULT_MODEL)
    local = Path(MODELS_DIR) / model_path
    load_path = str(local) if local.exists() else model_path

    logger.info(
        "Loading %d x faster-whisper model instances: %s  compute=%s  threads/instance=%d",
        POOL_SIZE, load_path, COMPUTE_TYPE, CPU_THREADS,
    )
    t0 = time.perf_counter()

    _model_pool = []
    for i in range(POOL_SIZE):
        m = WhisperModel(
            load_path,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            num_workers=1,
        )
        _model_pool.append(m)
        logger.info("  instance %d/%d loaded", i + 1, POOL_SIZE)

    logger.info("All %d instances loaded in %.2fs", POOL_SIZE, time.perf_counter() - t0)

    # Queue holds available model instances (acts as a resource pool)
    _pool_queue = asyncio.Queue()
    for m in _model_pool:
        _pool_queue.put_nowait(m)

    # Caps total concurrent inference; extra requests wait here (not 503)
    _request_semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    # Dedicated thread pool so each model instance can run truly in parallel
    _executor = ThreadPoolExecutor(max_workers=POOL_SIZE)

    yield

    _executor.shutdown(wait=False)
    _model_pool = []


app = FastAPI(
    title="STT Microservice",
    description="Speech-to-Text via faster-whisper — RU / EN / UZ — annotation tool backend",
    version="3.0.0",
    lifespan=lifespan,
)


# ── Schemas ─────────────────────────────────────────────────────────────────
class TranscriptResponse(BaseModel):
    text: str
    language: str
    language_probability: float
    duration_sec: float
    inference_ms: int
    queue_wait_ms: int


# ── Helpers ─────────────────────────────────────────────────────────────────
def convert_to_wav(src: str, dst: str) -> None:
    try:
        (
            ffmpeg
            .input(src)
            .output(dst, ar=16000, ac=1, f="wav", loglevel="error")
            .overwrite_output()
            .run()
        )
    except ffmpeg.Error as e:
        raise HTTPException(status_code=400,
                            detail=f"Audio conversion failed: {e.stderr.decode()[:300]}")


def run_inference(model: WhisperModel, wav_path: str, language: str) -> tuple[str, str, float]:
    lang_arg = None if language == "auto" else language
    segments, info = model.transcribe(
        wav_path,
        language=lang_arg,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language, info.language_probability


async def transcribe_with_pool(wav_path: str, language: str) -> tuple[str, str, float, int]:
    """Borrow a model instance from the pool, run inference, return it."""
    t_wait_start = time.perf_counter()
    model = await _pool_queue.get()
    queue_wait_ms = int((time.perf_counter() - t_wait_start) * 1000)

    try:
        loop = asyncio.get_event_loop()
        text, lang, prob = await loop.run_in_executor(
            _executor, run_inference, model, wav_path, language
        )
        return text, lang, prob, queue_wait_ms
    finally:
        _pool_queue.put_nowait(model)


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok" if _model_pool else "model not loaded",
        "model": DEFAULT_MODEL,
        "pool_size": POOL_SIZE,
        "available_instances": _pool_queue.qsize() if _pool_queue else 0,
        "max_concurrent": MAX_CONCURRENT,
        "compute_type": COMPUTE_TYPE,
        "cpu_threads_per_instance": CPU_THREADS,
    }


@app.post("/transcribe", response_model=TranscriptResponse)
async def transcribe(
    file: UploadFile = File(..., description="Audio file (wav, mp3, ogg, flac, m4a)"),
    language: str    = Form("auto", description="Language: ru | en | uz | auto"),
):
    if not _model_pool:
        raise HTTPException(status_code=503, detail="Model not ready")
    if language not in SUPPORTED_LANGS:
        raise HTTPException(status_code=400, detail=f"language must be one of {SUPPORTED_LANGS}")

    suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    tmp_in  = tempfile.mktemp(suffix=suffix,  prefix=f"stt_in_{uuid.uuid4().hex}_")
    tmp_wav = tempfile.mktemp(suffix=".wav",  prefix=f"stt_wav_{uuid.uuid4().hex}_")

    # Caps total concurrent requests in flight; beyond this they queue here
    # with a 202-style wait rather than hammering the model pool.
    async with _request_semaphore:
        try:
            content = await file.read()
            with open(tmp_in, "wb") as f:
                f.write(content)

            if suffix != ".wav":
                convert_to_wav(tmp_in, tmp_wav)
            else:
                tmp_wav = tmp_in

            t0 = time.perf_counter()
            text, detected_lang, lang_prob, queue_wait_ms = await transcribe_with_pool(
                tmp_wav, language
            )
            total_ms = int((time.perf_counter() - t0) * 1000)

            logger.info(
                "Transcribed in %dms (queue_wait=%dms) | lang=%s(%.2f) | text=%s",
                total_ms, queue_wait_ms, detected_lang, lang_prob, text[:80],
            )

            return TranscriptResponse(
                text=text,
                language=detected_lang,
                language_probability=round(lang_prob, 3),
                duration_sec=round(total_ms / 1000, 3),
                inference_ms=total_ms - queue_wait_ms,
                queue_wait_ms=queue_wait_ms,
            )

        finally:
            for p in {tmp_in, tmp_wav}:
                Path(p).unlink(missing_ok=True)