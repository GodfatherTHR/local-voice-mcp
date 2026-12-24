#!/usr/bin/env python3
"""Local low-latency bilingual voice MCP server.

Exposes five tools over MCP stdio:
    listen, listen_bangla, speak, converse, list_voices

Models (all local, CPU-only, no PyTorch, no GPU):
    * English STT: Faster-Whisper Small, CTranslate2 INT8, CPU, 4 threads,
      Silero VAD
    * Bangla STT: OmiKhan/bangla-asr-whisper-medium-live-ct2, CTranslate2
      INT8, CPU, 4 threads, language="bn", beam_size=1; captured audio is
      normalized to 16 kHz mono with librosa
    * English TTS: NeuTTS Mini 1 (neuphonic/neutts-mini-1), GGUF on CPU,
      streaming
    * Bangla TTS: Piper bn_BD-google-medium (rhasspy/piper-voices), ONNX on
      CPU; `speak` auto-routes any text containing Bangla script
      ([\\u0980-\\u09FF]) to Piper and everything else to NeuTTS

Everything is local and runs in memory. The server never writes model output
audio to disk. Missing Bangla models never block the English paths: the
Bangla loaders record an error and the English tools keep working. Piper
bn_BD loads eagerly at startup; Bangla Whisper-medium loads lazily on the
first listen_bangla call (its CTranslate2 load peak can bad-allocate next
to the resident English models on a memory-tight machine) and then stays
resident for the process lifetime.

IMPORTANT: stdout is the MCP JSON-RPC transport. Nothing in this file may
print to stdout. All diagnostics go to stderr, and library calls that might
print are wrapped in _quiet_stdout().
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import queue
import re
import sys
import threading
import time
import unicodedata
import warnings
from collections import deque
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment hygiene. Must happen before numpy / onnxruntime / HF imports so
# that thread pools are sized correctly and no library writes to stdout.
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

# A foreign mkl_rt.dll on PATH (Oracle XE's bin directory on Windows) is picked
# up by CTranslate2 and makes Whisper fail with "mkl_malloc: failed to allocate
# memory". Keep PATH entries that carry their own mkl_rt.dll out of this process.
_path_entries = os.environ.get("PATH", "").split(os.pathsep)
_safe_path_entries = [
    entry
    for entry in _path_entries
    if not entry or not (Path(entry) / "mkl_rt.dll").is_file()
]
if _safe_path_entries != _path_entries:
    os.environ["PATH"] = os.pathsep.join(_safe_path_entries)

# mcp 1.26 + pydantic-settings emits a harmless forward-reference warning on
# import. Keep the MCP stderr log readable for users and harnesses.
warnings.filterwarnings(
    "ignore",
    message="Field 'lifespan' has an incomplete definition.*",
)

import anyio
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from mcp.server.fastmcp import FastMCP
from neutts import NeuTTSMini

# Bangla TTS/STT extras. Imported defensively: if piper-tts or librosa is not
# installed, the Bangla loaders record the error and the English paths keep
# working instead of the whole server failing to start. piper-tts 1.9 renamed
# the import package to piper_tts (`import piper` still works with a
# DeprecationWarning, which we do not want on stderr), so prefer piper_tts.
try:
    from piper_tts import PiperVoice, SynthesisConfig
except Exception:  # noqa: BLE001 - Bangla TTS is optional at import time
    PiperVoice = None  # type: ignore[assignment,misc]
    SynthesisConfig = None  # type: ignore[assignment,misc]

try:
    import librosa
except Exception:  # noqa: BLE001 - fall back to _resample_linear
    librosa = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(
    os.environ.get("VOICE_MCP_MODELS_DIR", str(PROJECT_ROOT / "models"))
).expanduser()
_WHISPER_ENV = os.environ.get("VOICE_MCP_WHISPER_DIR", "").strip()
if _WHISPER_ENV:
    WHISPER_DIR = Path(_WHISPER_ENV).expanduser()
    if not WHISPER_DIR.is_absolute():
        WHISPER_DIR = (PROJECT_ROOT / WHISPER_DIR).resolve()
elif (MODELS_DIR / "faster-whisper-small-int8" / "model.bin").is_file():
    # Already-quantized CTranslate2 weights: half the cold-read size of the
    # fp16 Systran checkpoint and slightly faster on this CPU.
    WHISPER_DIR = MODELS_DIR / "faster-whisper-small-int8"
else:
    WHISPER_DIR = MODELS_DIR / "faster-whisper-small"

CPU_THREADS = max(1, min(8, int(os.environ.get("VOICE_MCP_CPU_THREADS", "4"))))
WHISPER_BEAM_SIZE = max(1, min(5, int(os.environ.get("VOICE_MCP_BEAM_SIZE", "1"))))
WHISPER_COMPUTE = os.environ.get("VOICE_MCP_WHISPER_COMPUTE", "int8").strip() or "int8"
WHISPER_DEVICE = os.environ.get("VOICE_MCP_WHISPER_DEVICE", "cpu").strip() or "cpu"
INPUT_DEVICE_ENV = os.environ.get("VOICE_MCP_INPUT_DEVICE", "").strip()
OUTPUT_DEVICE_ENV = os.environ.get("VOICE_MCP_OUTPUT_DEVICE", "").strip()

# Bangla STT: OmiKhan/bangla-asr-whisper-medium-live-ct2 (CTranslate2 INT8).
# Always CPU / int8 / 4 threads / language="bn" / beam_size=1, per the model
# card; the beam is pinned to 1 regardless of VOICE_MCP_BEAM_SIZE. Downloaded
# once by download_models.py into MODELS_DIR; never fetched at server startup.
BANGLA_WHISPER_REPO = "OmiKhan/bangla-asr-whisper-medium-live-ct2"
_BANGLA_WHISPER_ENV = os.environ.get("VOICE_MCP_BANGLA_WHISPER_DIR", "").strip()
if _BANGLA_WHISPER_ENV:
    BANGLA_WHISPER_DIR = Path(_BANGLA_WHISPER_ENV).expanduser()
    if not BANGLA_WHISPER_DIR.is_absolute():
        BANGLA_WHISPER_DIR = (PROJECT_ROOT / BANGLA_WHISPER_DIR).resolve()
else:
    BANGLA_WHISPER_DIR = MODELS_DIR / "bangla-asr-whisper-medium-live-ct2"
BANGLA_WHISPER_BEAM_SIZE = 1

# Bangla TTS: Piper voice bn_BD-google-medium (rhasspy/piper-voices,
# bn/bn_BD/google/medium/). CPU ONNX via piper-tts; the .onnx.json config
# must sit next to the weights. Downloaded once by download_models.py.
BANGLA_TTS_REPO = "rhasspy/piper-voices"
_BANGLA_TTS_ENV = os.environ.get("VOICE_MCP_BANGLA_TTS_DIR", "").strip()
if _BANGLA_TTS_ENV:
    BANGLA_TTS_DIR = Path(_BANGLA_TTS_ENV).expanduser()
    if not BANGLA_TTS_DIR.is_absolute():
        BANGLA_TTS_DIR = (PROJECT_ROOT / BANGLA_TTS_DIR).resolve()
else:
    BANGLA_TTS_DIR = MODELS_DIR / "bangla"
BANGLA_TTS_MODEL = BANGLA_TTS_DIR / "bn_BD-google-medium.onnx"
BANGLA_TTS_CONFIG = BANGLA_TTS_DIR / "bn_BD-google-medium.onnx.json"
BANGLA_TTS_VOICE_ID = "bn_BD-google-medium"
# Female speaker for bn_BD-google-medium (16 speakers, ids 0-15). Speaker 15
# was confirmed by ear on the target machine as the female voice (raw files
# here: bn/bn_BD/google/medium/samples/speaker_15.mp3); override with
# VOICE_MCP_BANGLA_SPEAKER_ID if you prefer a different speaker.
BANGLA_SPEAKER_ID = max(
    0,
    min(
        15,
        int(os.environ.get("VOICE_MCP_BANGLA_SPEAKER_ID", "15").strip() or "15"),
    ),
)

# NeuTTS Mini 1 (GGUF, CPU). The ~80 MB model files live in the standard
# Hugging Face cache; override NEUTTS_MODEL_DIR to pin an explicit local
# snapshot directory instead.
NEUTTS_REPO = "neuphonic/neutts-mini-1"
NEUTTS_MODEL_DIR = os.environ.get("NEUTTS_MODEL_DIR", "").strip() or None
NEUTTS_TELEMETRY = os.environ.get("NEUTTS_TELEMETRY", "0").strip() or "0"
DEFAULT_VOICE = os.environ.get("VOICE_MCP_DEFAULT_VOICE", "amelia").strip() or "amelia"
SAMPLE_RATE_IN = 16_000
FRAME_MS = 30
MIN_SPEECH_SECONDS = 0.25

# NeuTTS voice -> language code for infer/infer_stream. Voices without an
# entry default to English.
_VOICE_LANGUAGES = {
    "amelia": "en",
    "oscar": "en",
    "jonas": "de",
    "lucia": "es",
    "camille": "fr",
    "wei": "zh",
    "lena": "de",
    "felix": "de",
    "carmen": "es",
    "diego": "es",
    "chloe": "fr",
    "louis": "fr",
    "giulia": "it",
    "marco": "it",
    "haruka": "ja",
    "kenji": "ja",
    "minji": "ko",
    "junho": "ko",
    "rafael": "pt",
    "beatriz": "pt",
    "mei": "zh",
    "hao": "zh",
}

# ---------------------------------------------------------------------------
# Logging (stderr only)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("local-voice-mcp")

for _noisy_logger in (
    "faster_whisper",
    "ctranslate2",
    "huggingface_hub",
    "httpx",
    "httpcore",
    "urllib3",
    "neutts",
):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)


def _quiet_stdout() -> Iterator[None]:
    """Redirect Python-level stdout to stderr for the duration of the block.

    The MCP stdio transport keeps its own reference to the real stdout buffer
    (see mcp.server.stdio.stdio_server), so this cannot corrupt JSON-RPC.
    """

    @contextlib.contextmanager
    def _redirect() -> Iterator[None]:
        if sys.stderr is None:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                with contextlib.redirect_stdout(devnull):
                    yield
        else:
            with contextlib.redirect_stdout(sys.stderr):
                yield

    return _redirect()


# ---------------------------------------------------------------------------
# Model lifecycle
# ---------------------------------------------------------------------------
@dataclass
class AppState:
    tts: NeuTTSMini | None = None
    voices: tuple[str, ...] = ()
    tts_sample_rate: int = 24_000
    tts_error: BaseException | None = None
    tts_ready: threading.Event = field(default_factory=threading.Event)
    whisper: WhisperModel | None = None
    whisper_error: BaseException | None = None
    whisper_ready: threading.Event = field(default_factory=threading.Event)
    # Bangla models. Loaded once at startup alongside the English ones, but
    # fully independent: a missing/broken Bangla model sets its error field
    # and never blocks the English tools.
    whisper_bn: WhisperModel | None = None
    whisper_bn_error: BaseException | None = None
    whisper_bn_ready: threading.Event = field(default_factory=threading.Event)
    # Bangla Whisper loads lazily on first use (see _require_whisper_bn);
    # this lock serializes that first load between concurrent callers.
    whisper_bn_lock: threading.Lock = field(default_factory=threading.Lock)
    piper_bn: PiperVoice | None = None
    piper_bn_error: BaseException | None = None
    piper_bn_ready: threading.Event = field(default_factory=threading.Event)
    piper_bn_sample_rate: int = 22_050


_state: AppState | None = None
_audio_lock = threading.RLock()


def _require_state() -> AppState:
    if _state is None:
        raise RuntimeError(
            "Voice models are not ready yet. The server is still starting."
        )
    return _state


def _require_tts(state: AppState) -> tuple[NeuTTSMini, tuple[str, ...]]:
    if not state.tts_ready.is_set():
        log.info("Waiting for NeuTTS to finish loading...")
        state.tts_ready.wait()
    if state.tts_error is not None:
        raise RuntimeError(
            f"NeuTTS failed to load: {state.tts_error}"
        ) from state.tts_error
    if state.tts is None:
        raise RuntimeError("NeuTTS is not available")
    return state.tts, state.voices


def _require_whisper(state: AppState) -> WhisperModel:
    if not state.whisper_ready.is_set():
        log.info("Waiting for Whisper to finish loading...")
        state.whisper_ready.wait()
    if state.whisper_error is not None:
        raise RuntimeError(
            f"Whisper failed to load: {state.whisper_error}"
        ) from state.whisper_error
    if state.whisper is None:
        raise RuntimeError("Whisper is not available")
    return state.whisper


def _require_whisper_bn(state: AppState) -> WhisperModel:
    """Return the Bangla Whisper model, loading it on first use.

    Bangla Whisper-medium (~816 MB INT8) is lazy-loaded instead of eager at
    startup: its CTranslate2 load peak can bad-allocate when the English
    models are already resident on a memory-tight machine (observed on the
    target box: ~27/30 GB system commit in use). Loading on first
    `listen_bangla` call — then keeping it resident for the process
    lifetime — keeps English startup fast and lets the load succeed
    whenever the machine has headroom. A failed load is cached in
    `whisper_bn_error` and re-raised immediately on later calls; clear it
    only by restarting the server. Caller should already hold _audio_lock
    (the tool impls do), and `whisper_bn_lock` serializes first-load races.
    """
    if state.whisper_bn is not None:
        return state.whisper_bn
    if state.whisper_bn_error is not None:
        raise RuntimeError(
            f"Bangla Whisper failed to load: {state.whisper_bn_error}"
        ) from state.whisper_bn_error
    with state.whisper_bn_lock:
        if state.whisper_bn is not None:
            return state.whisper_bn
        if state.whisper_bn_error is not None:
            raise RuntimeError(
                f"Bangla Whisper failed to load: {state.whisper_bn_error}"
            ) from state.whisper_bn_error
        _load_whisper_bn_into(state)
        # _load_whisper_bn_into always sets whisper_bn_ready; normalize the
        # error state for callers that check the fields directly.
        state.whisper_bn_ready.set()
    if state.whisper_bn_error is not None:
        raise RuntimeError(
            f"Bangla Whisper failed to load: {state.whisper_bn_error}"
        ) from state.whisper_bn_error
    if state.whisper_bn is None:
        raise RuntimeError("Bangla Whisper is not available")
    return state.whisper_bn


def _require_piper_bn(state: AppState) -> PiperVoice:
    if not state.piper_bn_ready.is_set():
        log.info("Waiting for Piper bn_BD to finish loading...")
        state.piper_bn_ready.wait()
    if state.piper_bn_error is not None:
        raise RuntimeError(
            f"Piper bn_BD failed to load: {state.piper_bn_error}"
        ) from state.piper_bn_error
    if state.piper_bn is None:
        raise RuntimeError("Piper bn_BD is not available")
    return state.piper_bn


def _missing_model_error() -> RuntimeError:
    return RuntimeError(
        "Local voice models were not found.\n"
        f"  Whisper: {WHISPER_DIR / 'model.bin'}\n"
        f"  NeuTTS:  Hugging Face repo {NEUTTS_REPO!r} (GGUF files, cached "
        "under ~/.cache/huggingface or $HF_HOME; set NEUTTS_MODEL_DIR to "
        "pin a local snapshot)\n"
        "Run download_models.py with this project's Python before starting "
        "the server."
    )


def _missing_bangla_whisper_error() -> RuntimeError:
    return RuntimeError(
        "Bangla Whisper model was not found.\n"
        f"  Expected: {BANGLA_WHISPER_DIR / 'model.bin'}\n"
        f"  Source repo: {BANGLA_WHISPER_REPO!r} (CTranslate2 INT8)\n"
        "Run download_models.py with this project's Python to fetch it "
        "(or set VOICE_MCP_BANGLA_WHISPER_DIR). English listen still works."
    )


def _missing_bangla_tts_error() -> RuntimeError:
    return RuntimeError(
        "Bangla Piper voice was not found.\n"
        f"  Model:  {BANGLA_TTS_MODEL}\n"
        f"  Config: {BANGLA_TTS_CONFIG}\n"
        f"  Source: Hugging Face repo {BANGLA_TTS_REPO!r} under "
        "bn/bn_BD/google/medium/\n"
        "Run download_models.py with this project's Python to fetch both "
        "files (or set VOICE_MCP_BANGLA_TTS_DIR). English speak still works."
    )


def _warm_up_tts(state: AppState) -> None:
    if state.tts is None:
        return
    started = time.perf_counter()
    voice = DEFAULT_VOICE if DEFAULT_VOICE in state.voices else state.voices[0]
    try:
        state.tts.infer(
            "Hello, this is a warm-up.",
            speaker=voice,
            language=_voice_language(voice),
        )
    except Exception:
        log.warning("NeuTTS warm-up failed; TTS may still work", exc_info=True)
    log.info("TTS warm-up finished in %.2fs", time.perf_counter() - started)


def _load_neutts_into(state: AppState) -> None:
    log.info(
        "Loading NeuTTS Mini 1 (%s, threads=%d)...",
        NEUTTS_REPO,
        CPU_THREADS,
    )
    started = time.perf_counter()
    kwargs: dict[str, object] = {
        "n_threads": CPU_THREADS,
        "telemetry": NEUTTS_TELEMETRY != "0",
    }
    if NEUTTS_MODEL_DIR:
        kwargs["backbone_repo"] = NEUTTS_MODEL_DIR
    tts = NeuTTSMini(**kwargs)  # type: ignore[arg-type]
    voices = tuple(getattr(tts, "SPEAKERS", None) or NeuTTSMini.SPEAKERS)
    if not voices:
        raise RuntimeError("NeuTTS voice list is empty")
    sample_rate = int(getattr(tts, "sample_rate", 24_000) or 24_000)
    log.info(
        "NeuTTS loaded in %.1fs (%d voices, %s Hz)",
        time.perf_counter() - started,
        len(voices),
        sample_rate,
    )
    state.tts = tts
    state.voices = voices
    state.tts_sample_rate = sample_rate
    _warm_up_tts(state)
    log.info("NeuTTS is ready")


def _warm_up_stt(state: AppState) -> None:
    if state.whisper is None:
        return
    started = time.perf_counter()
    # No _audio_lock here: a waiting `listen` holds that lock while it waits
    # for whisper_ready, and this thread sets that event.
    try:
        if state.tts is not None and state.voices:
            voice = (
                DEFAULT_VOICE
                if DEFAULT_VOICE in state.voices
                else state.voices[0]
            )
            warm_audio = state.tts.infer(
                "Hello, this is a warm-up.",
                speaker=voice,
                language=_voice_language(voice),
            )
            stt_audio = _resample_linear(
                np.asarray(warm_audio, dtype=np.float32),
                state.tts_sample_rate,
                SAMPLE_RATE_IN,
            )
        else:
            stt_audio = np.zeros(SAMPLE_RATE_IN * 2, dtype=np.float32)
        segments, _ = state.whisper.transcribe(
            stt_audio,
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        list(segments)
    except Exception:
        log.warning("Whisper warm-up failed", exc_info=True)
    log.info("STT warm-up finished in %.2fs", time.perf_counter() - started)


def _load_whisper_into(state: AppState) -> None:
    """Load Whisper once, in the background, then release waiting tools."""
    try:
        with _quiet_stdout():
            if not (WHISPER_DIR / "model.bin").is_file():
                raise _missing_model_error()
            log.info(
                "Loading Faster-Whisper Small (%s, %s, threads=%d, beam=%d)...",
                WHISPER_DEVICE,
                WHISPER_COMPUTE,
                CPU_THREADS,
                WHISPER_BEAM_SIZE,
            )
            started = time.perf_counter()
            whisper = WhisperModel(
                str(WHISPER_DIR),
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE,
                cpu_threads=CPU_THREADS,
                num_workers=1,
                local_files_only=True,
            )
            log.info(
                "Faster-Whisper loaded in %.1fs",
                time.perf_counter() - started,
            )
            state.whisper = whisper
            _warm_up_stt(state)
            log.info("Whisper is ready")
    except Exception as error:
        state.whisper_error = error
        log.exception("Whisper failed to load; listen/converse will fail")
    finally:
        state.whisper_ready.set()


def _warm_up_bangla_tts(state: AppState) -> None:
    if state.piper_bn is None or SynthesisConfig is None:
        return
    started = time.perf_counter()
    try:
        for _chunk in state.piper_bn.synthesize(
            "হ্যালো, এটি একটি ওয়ার্ম-আপ।",
            syn_config=SynthesisConfig(speaker_id=BANGLA_SPEAKER_ID),
        ):
            pass
    except Exception:
        log.warning("Piper bn_BD warm-up failed; TTS may still work", exc_info=True)
    log.info("Piper bn_BD warm-up finished in %.2fs", time.perf_counter() - started)


def _warm_up_bangla_stt(state: AppState) -> None:
    if state.whisper_bn is None:
        return
    started = time.perf_counter()
    try:
        warm_audio = _to_16k_mono(
            np.zeros(SAMPLE_RATE_IN * 2, dtype=np.float32), SAMPLE_RATE_IN
        )
        segments, _info = state.whisper_bn.transcribe(
            warm_audio,
            language="bn",
            beam_size=BANGLA_WHISPER_BEAM_SIZE,
            vad_filter=True,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        list(segments)
    except Exception:
        log.warning("Bangla Whisper warm-up failed", exc_info=True)
    log.info("Bangla STT warm-up finished in %.2fs", time.perf_counter() - started)


def _load_whisper_bn_into(state: AppState) -> None:
    """Load Bangla Whisper once, in the background, then release callers."""
    try:
        with _quiet_stdout():
            if not (BANGLA_WHISPER_DIR / "model.bin").is_file():
                raise _missing_bangla_whisper_error()
            log.info(
                "Loading Bangla Faster-Whisper (%s, cpu/int8, threads=4, "
                "beam=%d)...",
                BANGLA_WHISPER_DIR,
                BANGLA_WHISPER_BEAM_SIZE,
            )
            started = time.perf_counter()
            whisper_bn = WhisperModel(
                str(BANGLA_WHISPER_DIR),
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                num_workers=1,
                local_files_only=True,
            )
            log.info(
                "Bangla Faster-Whisper loaded in %.1fs",
                time.perf_counter() - started,
            )
            state.whisper_bn = whisper_bn
            _warm_up_bangla_stt(state)
            log.info("Bangla Whisper is ready")
    except Exception as error:
        state.whisper_bn_error = error
        log.exception(
            "Bangla Whisper failed to load; listen_bangla will fail "
            "(English listen is unaffected)"
        )
    finally:
        state.whisper_bn_ready.set()


def _load_piper_bn_into(state: AppState) -> None:
    """Load Piper bn_BD once, in the background, then release callers."""
    try:
        with _quiet_stdout():
            if PiperVoice is None:
                raise RuntimeError(
                    "piper-tts is not installed. Run: "
                    "python -m pip install -r requirements.txt"
                )
            if not BANGLA_TTS_MODEL.is_file() or not BANGLA_TTS_CONFIG.is_file():
                raise _missing_bangla_tts_error()
            log.info("Loading Piper bn_BD (%s, CPU)...", BANGLA_TTS_MODEL)
            started = time.perf_counter()
            voice = PiperVoice.load(
                str(BANGLA_TTS_MODEL),
                config_path=str(BANGLA_TTS_CONFIG),
                use_cuda=False,
            )
            sample_rate = int(getattr(voice.config, "sample_rate", 0) or 0)
            if sample_rate <= 0:
                raise RuntimeError(
                    f"Piper bn_BD config has invalid sample_rate: {sample_rate}"
                )
            log.info(
                "Piper bn_BD loaded in %.1fs (%s Hz)",
                time.perf_counter() - started,
                sample_rate,
            )
            state.piper_bn = voice
            state.piper_bn_sample_rate = sample_rate
            _warm_up_bangla_tts(state)
            log.info("Piper bn_BD is ready")
    except Exception as error:
        state.piper_bn_error = error
        log.exception(
            "Piper bn_BD failed to load; Bangla speak will fail "
            "(English speak is unaffected)"
        )
    finally:
        state.piper_bn_ready.set()


def _load_models_background(state: AppState) -> None:
    try:
        with _quiet_stdout():
            _load_neutts_into(state)
    except Exception as error:
        state.tts_error = error
        log.exception("NeuTTS failed to load; speak/list_voices will fail")
    finally:
        state.tts_ready.set()

    try:
        with _quiet_stdout():
            _load_whisper_into(state)
    except Exception as error:
        state.whisper_error = error
        log.exception("Whisper loader crashed; listen/converse will fail")
    finally:
        state.whisper_ready.set()

    # Piper bn_BD is small and loads eagerly here. Bangla Whisper-medium is
    # deliberately NOT loaded at startup (see _require_whisper_bn); it loads
    # lazily on the first listen_bangla call.
    try:
        with _quiet_stdout():
            _load_piper_bn_into(state)
    except Exception as error:
        state.piper_bn_error = error
        log.exception("Piper bn_BD loader crashed; Bangla speak will fail")
    finally:
        state.piper_bn_ready.set()


def load_models() -> AppState:
    """Load all models synchronously (used by test_audio.py).

    English failures raise (they are required). Bangla failures only record
    their error fields and log a warning, so the English test path still
    runs when the Bangla weights have not been downloaded yet.
    """
    state = AppState()
    _load_neutts_into(state)
    state.tts_ready.set()
    _load_whisper_into(state)
    if state.whisper_error is not None:
        raise RuntimeError(
            f"Whisper failed to load: {state.whisper_error}"
        ) from state.whisper_error
    # Bangla Whisper is lazy in the server; trigger its first-use load here
    # so test_audio.py sees the same failures/warnings. Failure only warns.
    try:
        _require_whisper_bn(state)
    except Exception:
        pass  # recorded in state.whisper_bn_error; warned about below
    _load_piper_bn_into(state)
    if state.whisper_bn_error is not None:
        log.warning(
            "Bangla Whisper not loaded (%s); listen_bangla/tests need "
            "download_models.py",
            state.whisper_bn_error,
        )
    if state.piper_bn_error is not None:
        log.warning(
            "Piper bn_BD not loaded (%s); Bangla speak needs "
            "download_models.py",
            state.piper_bn_error,
        )
    return state


@contextlib.asynccontextmanager
async def lifespan(_server: FastMCP) -> AsyncIterator[None]:
    global _state
    log.info("Starting local voice MCP server")
    # Both models load exactly once, in the background, so the MCP handshake
    # completes immediately even on a slow HDD. Tools wait on the readiness
    # events; they never initialize a model themselves.
    state = AppState()
    _state = state
    threading.Thread(
        target=_load_models_background,
        args=(state,),
        name="model-loader",
        daemon=True,
    ).start()
    log.info("MCP endpoint ready; loading voice models in the background")
    try:
        yield
    finally:
        _state = None
        log.info("Local voice MCP server stopped")


# ---------------------------------------------------------------------------
# Text cleanup and chunking
# ---------------------------------------------------------------------------
_FENCED_CODE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_FOOTNOTE_RE = re.compile(r"\[\^[^\]]+\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_QUOTE_RE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)
_HR_RE = re.compile(r"^\s*([-*_]\s*){3,}$", re.MULTILINE)
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0001f1e6-\U0001f1ff"
    "\ufe0f\u200d"
    "]+"
)
_ESCAPED_MARKDOWN_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!])")
_BANGLA_RE = re.compile(r"[\u0980-\u09FF]")

_MARKDOWN_ENTITIES = {
    "&amp;": " and ",
    "&lt;": " ",
    "&gt;": " ",
    "&quot;": '"',
    "&#39;": "'",
    "&nbsp;": " ",
}


def clean_markdown(text: str) -> str:
    """Turn Markdown/LLM formatting into natural prose for TTS."""
    if not text:
        return ""

    text = _FENCED_CODE_RE.sub(" ", text)
    text = _IMAGE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _FOOTNOTE_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _QUOTE_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _NUMBERED_RE.sub("", text)
    text = _HR_RE.sub(" ", text)
    text = text.replace("`", "")
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = text.replace("*", " ").replace("|", " ")
    text = _ESCAPED_MARKDOWN_RE.sub(r"\1", text)
    text = _EMOJI_RE.sub(" ", text)

    for entity, replacement in _MARKDOWN_ENTITIES.items():
        text = text.replace(entity, replacement)

    text = "".join(
        character
        for character in text
        if character in "\n\t" or unicodedata.category(character)[0] != "C"
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _split_for_speech(text: str, max_chars: int = 300) -> list[str]:
    """Split prose into sentence-sized synthesis chunks.

    The sentence class includes the Bangla danda (।, U+0964) so Bangla
    replies chunk on sentence boundaries like English ones do.
    """
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?\u0964])\s+", text)
        if part.strip()
    ]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = sentence.rfind(", ", 0, max_chars)
            if cut < max_chars // 2:
                cut = sentence.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].lstrip(" ,")
        if sentence:
            chunks.append(sentence)
    return chunks


def _voice_language(voice: str) -> str:
    return _VOICE_LANGUAGES.get((voice or "").strip().lower(), "en")


def _is_bangla(text: str) -> bool:
    """True when the text contains any Bangla-script character."""
    return bool(_BANGLA_RE.search(text or ""))


# ---------------------------------------------------------------------------
# Audio capture, playback, and resampling
# ---------------------------------------------------------------------------
def _resample_linear(
    samples: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    if source_rate == target_rate or samples.size <= 1:
        return np.asarray(samples, dtype=np.float32)
    target_length = max(1, int(round(samples.size * target_rate / source_rate)))
    source_positions = np.arange(samples.size, dtype=np.float64)
    target_positions = np.arange(target_length, dtype=np.float64) * (
        samples.size / target_length
    )
    return np.interp(target_positions, source_positions, samples).astype(
        np.float32
    )


def _to_16k_mono(samples: np.ndarray, source_rate: int) -> np.ndarray:
    """Normalize audio to 16 kHz mono float32 for the Bangla STT model.

    Uses librosa's resampler (soxr) when available so the Bangla path meets
    the "load 16 kHz mono via librosa" requirement; falls back to the linear
    resampler above when librosa is missing or the rate is already 16 kHz
    (the normal mic-capture path, where _capture_speech already returns
    16 kHz mono).
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == SAMPLE_RATE_IN or audio.size <= 1:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if librosa is not None:
        try:
            with _quiet_stdout():
                resampled = librosa.resample(
                    y=audio,
                    orig_sr=int(source_rate),
                    target_sr=SAMPLE_RATE_IN,
                )
            return np.ascontiguousarray(
                np.asarray(resampled, dtype=np.float32).reshape(-1)
            )
        except Exception:
            log.warning(
                "librosa resample failed; falling back to linear resample",
                exc_info=True,
            )
    return np.ascontiguousarray(
        _resample_linear(audio, int(source_rate), SAMPLE_RATE_IN)
    )


def _rms_int16(samples: np.ndarray) -> float:
    values = samples.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(np.square(values))))


def _resolve_audio_device(setting: str, kind: str) -> int | None:
    if not setting:
        return None
    try:
        return int(setting)
    except ValueError:
        try:
            info = sd.query_devices(device=setting, kind=kind)
        except Exception as error:
            raise RuntimeError(
                f"Audio device {setting!r} was not found for {kind}. "
                "Set VOICE_MCP_INPUT_DEVICE or VOICE_MCP_OUTPUT_DEVICE to a "
                "device index or part of the device name."
            ) from error
        return int(info["index"])


def _input_device() -> int | None:
    return _resolve_audio_device(INPUT_DEVICE_ENV, "input")


def _output_device() -> int | None:
    return _resolve_audio_device(OUTPUT_DEVICE_ENV, "output")


def _select_input_samplerate() -> int:
    device = _input_device()
    try:
        sd.check_input_settings(
            device=device,
            channels=1,
            dtype="int16",
            samplerate=SAMPLE_RATE_IN,
        )
        return SAMPLE_RATE_IN
    except Exception:
        try:
            default_input = sd.query_devices(device=device, kind="input")
            fallback_rate = int(round(float(default_input["default_samplerate"])))
            sd.check_input_settings(
                device=device,
                channels=1,
                dtype="int16",
                samplerate=fallback_rate,
            )
            return fallback_rate
        except Exception as error:
            raise RuntimeError(
                "No usable microphone input device was found. "
                "Set a default recording device in the OS, or set "
                "VOICE_MCP_INPUT_DEVICE, and try again."
            ) from error


def _capture_speech(
    max_duration_seconds: float, silence_timeout: float
) -> np.ndarray:
    """Record 16 kHz mono float32 speech, stopping after trailing silence."""
    input_rate = _select_input_samplerate()
    block_frames = max(1, int(input_rate * FRAME_MS / 1000))
    frame_seconds = block_frames / input_rate

    calibration_frames = max(3, int(0.25 / frame_seconds))
    threshold_floor = 0.008
    threshold_ceiling = 0.045
    onset_frames_required = 3
    pre_roll: deque[np.ndarray] = deque(maxlen=6)

    def _threshold_for(noise: float) -> float:
        # In a loud room a pure multiple of the noise floor can sit above
        # speech, so cap the threshold. In a quiet room keep a low floor.
        return max(min(noise * 2.5, threshold_ceiling), threshold_floor)

    recorded: list[np.ndarray] = []
    speaking = False
    onset_run = 0
    last_voice_at = 0.0

    started = time.monotonic()
    deadline = started + max_duration_seconds

    # Use the callback API rather than stream.read(). PortAudio's WDM-KS
    # backend does not support blocking reads ("Blocking API not supported
    # yet"), while callbacks work with every backend on Windows.
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def _audio_callback(
        indata: np.ndarray,
        _frames: int,
        _time_info: object,
        _status: object,
    ) -> None:
        audio_queue.put(indata[:, 0].copy())

    def _next_frame() -> np.ndarray:
        try:
            return audio_queue.get(timeout=2.0)
        except queue.Empty as error:
            raise RuntimeError(
                "Microphone did not deliver audio frames. Check the selected "
                "input device and that it is not in exclusive use."
            ) from error

    try:
        with sd.InputStream(
            device=_input_device(),
            samplerate=input_rate,
            channels=1,
            dtype="int16",
            blocksize=block_frames,
            callback=_audio_callback,
        ):
            # Establish the room's noise floor before listening for speech.
            calibration: list[float] = []
            for _ in range(calibration_frames):
                calibration.append(_rms_int16(_next_frame()))
            noise_floor = max(float(np.mean(calibration)), 0.0015)
            threshold = _threshold_for(noise_floor)

            while time.monotonic() < deadline:
                frame = _next_frame()
                rms = _rms_int16(frame)
                now = time.monotonic()

                if not speaking:
                    pre_roll.append(frame)
                    if rms >= threshold:
                        onset_run += 1
                        if onset_run >= onset_frames_required:
                            speaking = True
                            recorded.extend(pre_roll)
                            pre_roll.clear()
                            last_voice_at = now
                            log.info(
                                "Speech detected; recording until %.1fs of silence",
                                silence_timeout,
                            )
                    else:
                        onset_run = 0
                        noise_floor = 0.98 * noise_floor + 0.02 * rms
                        threshold = _threshold_for(noise_floor)
                else:
                    recorded.append(frame)
                    if rms >= threshold * 0.65:
                        last_voice_at = now
                    elif now - last_voice_at >= silence_timeout:
                        break
    except sd.PortAudioError as error:
        raise RuntimeError(
            "Microphone recording failed. Check the selected input device "
            f"and that it is not in exclusive use. ({error})"
        ) from error

    if not recorded:
        return np.zeros(0, dtype=np.float32)

    # Drop trailing silence captured while waiting for the timeout.
    while len(recorded) > 1 and _rms_int16(recorded[-1]) < threshold * 0.65:
        recorded.pop()

    audio = np.concatenate(recorded).astype(np.float32) / 32768.0
    if audio.size / input_rate < MIN_SPEECH_SECONDS:
        return np.zeros(0, dtype=np.float32)

    if input_rate != SAMPLE_RATE_IN:
        audio = _resample_linear(audio, input_rate, SAMPLE_RATE_IN)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _play_audio(samples: np.ndarray, sample_rate: int) -> None:
    """Block until the waveform has been played through the default speaker."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return
    audio = np.clip(audio, -1.0, 1.0)
    device = _output_device()
    try:
        sd.play(audio, sample_rate, blocking=True, device=device)
    except sd.PortAudioError:
        # Some Windows endpoints only open at their mix rate (often 48 kHz).
        fallback_rate = int(
            round(
                float(
                    sd.query_devices(device=device, kind="output")[
                        "default_samplerate"
                    ]
                )
            )
        )
        if fallback_rate == sample_rate:
            raise
        sd.play(
            _resample_linear(audio, sample_rate, fallback_rate),
            fallback_rate,
            blocking=True,
            device=device,
        )


# ---------------------------------------------------------------------------
# Core tool implementations (blocking; run in worker threads by the tools)
# ---------------------------------------------------------------------------
def _synthesize(
    state: AppState, text: str, voice: str, speed: float = 1.0
) -> tuple[np.ndarray, int]:
    """Synthesize one chunk and return (float32 mono audio, sample rate).

    Kept for callers (tests, warm-ups) that want a complete waveform.
    `speed` is accepted for API compatibility; NeuTTS has no speaking-rate
    control, so it is graded by playback-rate adjustment in `_speak_impl`.
    """
    tts, _ = _require_tts(state)
    audio = tts.infer(
        text,
        speaker=voice,
        language=_voice_language(voice),
    )
    return (
        np.asarray(audio, dtype=np.float32).reshape(-1),
        state.tts_sample_rate,
    )


def _synthesize_bangla(
    state: AppState, text: str
) -> tuple[np.ndarray, int]:
    """Synthesize Bangla text with Piper bn_BD as one complete waveform.

    Used by warm-ups and tests; `speak` streams chunk-by-chunk instead.
    """
    voice = _require_piper_bn(state)
    if SynthesisConfig is None:
        raise RuntimeError("piper-tts SynthesisConfig is not available")
    parts: list[np.ndarray] = []
    for chunk in voice.synthesize(
        text, syn_config=SynthesisConfig(speaker_id=BANGLA_SPEAKER_ID)
    ):
        samples = np.asarray(chunk.audio_float_array, dtype=np.float32).reshape(-1)
        if samples.size:
            parts.append(samples)
    if not parts:
        return np.zeros(0, dtype=np.float32), state.piper_bn_sample_rate
    return np.concatenate(parts), state.piper_bn_sample_rate


def _speak_bangla_impl(state: AppState, cleaned: str, speed: float) -> str:
    """Speak already-cleaned Bangla text with Piper bn_BD (speaker 0).

    Caller holds _audio_lock and has validated `speed`. The NeuTTS `voice`
    argument does not apply here: bn_BD-google-medium has a single voice,
    addressed with SynthesisConfig(speaker_id=BANGLA_SPEAKER_ID).
    """
    if SynthesisConfig is None:
        raise RuntimeError("piper-tts SynthesisConfig is not available")
    voice = _require_piper_bn(state)
    chunks = _split_for_speech(cleaned)
    log.info(
        "Speaking Bangla %d characters in %d chunk(s) with Piper %s "
        "(speaker_id=%d, speed %.2fx via playback rate)",
        len(cleaned),
        len(chunks),
        BANGLA_TTS_VOICE_ID,
        BANGLA_SPEAKER_ID,
        speed,
    )

    sample_rate = state.piper_bn_sample_rate
    syn_config = SynthesisConfig(speaker_id=BANGLA_SPEAKER_ID)
    output_device = _output_device()

    with sd.OutputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=output_device,
    ) as stream:
        for index, chunk_text in enumerate(chunks, start=1):
            started = time.perf_counter()
            samples = 0
            for audio_chunk in voice.synthesize(
                chunk_text, syn_config=syn_config
            ):
                data = np.asarray(
                    audio_chunk.audio_float_array, dtype=np.float32
                ).reshape(-1)
                if data.size == 0:
                    continue
                if speed != 1.0:
                    data = _resample_linear(data, sample_rate, sample_rate / speed)
                stream.write(data)
                samples += data.size
            log.info(
                "Bangla chunk %d/%d: %.2fs audio streamed in %.2fs",
                index,
                len(chunks),
                samples / sample_rate,
                time.perf_counter() - started,
            )
    return "Spoken successfully."


def _speak_impl(state: AppState, text: str, voice: str, speed: float) -> str:
    with _audio_lock, _quiet_stdout():
        cleaned = clean_markdown(text)
        if not cleaned:
            return "Nothing to speak."

        try:
            speed_value = float(speed)
        except (TypeError, ValueError) as error:
            raise ValueError("speed must be a number between 0.5 and 2.0") from error
        if not 0.5 <= speed_value <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")

        # Bangla script routes to Piper bn_BD regardless of the NeuTTS voice
        # argument, so a Bangla reply never needs a voice id to succeed.
        if _is_bangla(cleaned):
            return _speak_bangla_impl(state, cleaned, speed_value)

        tts, voices = _require_tts(state)
        voice = (voice or DEFAULT_VOICE).strip()
        if voice not in voices:
            available = ", ".join(voices)
            raise ValueError(
                f"Unknown voice {voice!r}. Available voices: {available}"
            )
        speed = speed_value

        chunks = _split_for_speech(cleaned)
        log.info(
            "Speaking %d characters in %d chunk(s) with %s (speed %.2fx "
            "via playback rate)",
            len(cleaned),
            len(chunks),
            voice,
            speed,
        )

        sample_rate = state.tts_sample_rate
        language = _voice_language(voice)
        output_device = _output_device()

        # Stream each sentence straight to the speaker as NeuTTS produces it:
        # audio starts playing while the rest of the sentence is still being
        # made. `speed` is applied by declaring a playback rate offset by
        # that factor (same output rate, shifted pitch - acceptable for a
        # small on-device model).
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=output_device,
        ) as stream:
            for index, chunk_text in enumerate(chunks, start=1):
                started = time.perf_counter()
                samples = 0
                for audio_chunk in tts.infer_stream(
                    chunk_text, speaker=voice, language=language
                ):
                    data = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
                    if data.size == 0:
                        continue
                    if speed != 1.0:
                        data = _resample_linear(data, sample_rate, sample_rate / speed)
                    stream.write(data)
                    samples += data.size
                log.info(
                    "Chunk %d/%d: %.2fs audio streamed in %.2fs",
                    index,
                    len(chunks),
                    samples / sample_rate,
                    time.perf_counter() - started,
                )
        return "Spoken successfully."


def _listen_impl(
    state: AppState,
    max_duration_seconds: int,
    silence_timeout: float,
    language: str | None,
) -> str:
    with _audio_lock, _quiet_stdout():
        try:
            max_seconds = max(1.0, min(float(max_duration_seconds), 120.0))
        except (TypeError, ValueError) as error:
            raise ValueError("max_duration_seconds must be a number") from error
        try:
            silence_seconds = max(0.3, min(float(silence_timeout), 10.0))
        except (TypeError, ValueError) as error:
            raise ValueError("silence_timeout must be a number") from error

        log.info(
            "Listening (max %.0fs, silence timeout %.1fs)...",
            max_seconds,
            silence_seconds,
        )
        capture_started = time.perf_counter()
        audio = _capture_speech(max_seconds, silence_seconds)
        if audio.size == 0:
            log.info("No speech detected during capture")
            return "[No speech detected]"

        language = language.strip() if isinstance(language, str) else None
        if language == "":
            language = None

        transcription_started = time.perf_counter()
        if language is not None and language.lower() == "bn":
            # Bangla path: dedicated bn-tuned model, pinned language/beam,
            # 16 kHz mono normalized via librosa (_capture_speech already
            # returns 16 kHz mono, so this is normally a no-op copy).
            audio_bn = _to_16k_mono(audio, SAMPLE_RATE_IN)
            whisper_bn = _require_whisper_bn(state)
            segments, info = whisper_bn.transcribe(
                audio_bn,
                language="bn",
                beam_size=BANGLA_WHISPER_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
                temperature=0.0,
                without_timestamps=True,
            )
        else:
            whisper = _require_whisper(state)
            segments, info = whisper.transcribe(
                audio,
                language=language,
                beam_size=WHISPER_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
                temperature=0.0,
                without_timestamps=True,
            )
        text = " ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        ).strip()
        text = re.sub(r"\s+", " ", text)
        transcription_seconds = time.perf_counter() - transcription_started
        log.info(
            "Transcribed %.1fs of audio in %.2fs (language=%s, probability=%.2f)",
            audio.size / SAMPLE_RATE_IN,
            transcription_seconds,
            info.language,
            info.language_probability,
        )
        if not text:
            return "[No speech detected]"
        return text


def _converse_impl(
    state: AppState,
    prompt_to_speak: str,
    voice: str,
    max_listen_seconds: int,
    language: str | None = None,
) -> str:
    with _audio_lock, _quiet_stdout():
        response = _speak_impl(state, prompt_to_speak, voice, 1.0)
        if response != "Spoken successfully.":
            return "[No speech detected]"
        # Let the speaker output and room echo decay before opening the mic.
        time.sleep(0.3)
        return _listen_impl(state, max_listen_seconds, 1.5, language)


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "local-voice",
    instructions=(
        "Local bilingual speech tools (English + Bangla), CPU-only. Use "
        "listen to capture spoken input, listen_bangla for Bangla speech, "
        "speak to read a reply aloud, and converse for a single spoken "
        "prompt-and-reply turn. Speak auto-detects Bangla script "
        "([\\u0980-\\u09FF]): Bangla text is spoken with Piper bn_BD, all "
        "other text with English NeuTTS. Language rule: whenever the user "
        "speaks Bangla, reply in Bangladeshi Bangla script (বাংলা লিপি) — "
        "never Banglish / Roman Bangla — and keep spoken replies to 2-3 "
        "short lines. All audio stays on this machine."
    ),
    lifespan=lifespan,
)


@mcp.tool()
async def listen(
    max_duration_seconds: int = 15,
    silence_timeout: float = 1.5,
    language: str | None = None,
) -> str:
    """Record from the default microphone and return the transcript.

    Recording starts at 16 kHz mono, waits for speech onset, and stops after
    silence_timeout seconds of silence or at max_duration_seconds. Set
    language to an ISO code such as "en" to skip auto-detection; set
    language="bn" to transcribe with the Bangla model (same as
    listen_bangla).

    Returns "[No speech detected]" when nothing was said.
    """
    state = _require_state()
    return await anyio.to_thread.run_sync(
        functools.partial(
            _listen_impl,
            state,
            max_duration_seconds,
            silence_timeout,
            language,
        )
    )


@mcp.tool()
async def listen_bangla(
    max_duration_seconds: int = 20,
    silence_timeout: float = 1.2,
) -> str:
    """Record from the default microphone and transcribe Bangla speech.

    Uses the dedicated Bangla Whisper model
    (OmiKhan/bangla-asr-whisper-medium-live-ct2, CTranslate2 INT8 on CPU,
    language="bn", beam_size=1) on 16 kHz mono audio normalized with
    librosa. Recording waits for speech onset and stops after
    silence_timeout seconds of silence or at max_duration_seconds.

    Returns "[No speech detected]" when nothing was said.
    """
    state = _require_state()
    return await anyio.to_thread.run_sync(
        functools.partial(
            _listen_impl,
            state,
            max_duration_seconds,
            silence_timeout,
            "bn",
        )
    )


@mcp.tool()
async def speak(
    text: str,
    voice: str = DEFAULT_VOICE,
    speed: float = 1.0,
) -> str:
    """Read text aloud through the default speakers.

    Markdown is cleaned first. Long text is split into sentence-sized chunks
    that are streamed to the speaker as they are synthesized, then the call
    blocks until playback finishes. voice is a NeuTTS voice id from
    list_voices; speed is 0.5 to 2.0 (applied by playback-rate adjustment,
    so pitch shifts slightly with speed).

    Language routing is automatic: if the text contains any Bangla-script
    character ([\\u0980-\\u09FF]) it is spoken with Piper bn_BD
    (bn_BD-google-medium, female speaker_id=15) and the voice argument is ignored;
    otherwise it is spoken with the NeuTTS voice named by `voice`.
    """
    state = _require_state()
    return await anyio.to_thread.run_sync(
        functools.partial(_speak_impl, state, text, voice, speed)
    )


@mcp.tool()
async def converse(
    prompt_to_speak: str,
    voice: str = DEFAULT_VOICE,
    max_listen_seconds: int = 15,
    language: str | None = None,
) -> str:
    """Speak a prompt, pause briefly for echo to decay, then listen once.

    The prompt follows the same language routing as `speak` (Bangla script
    -> Piper bn_BD). Set language="bn" to transcribe the reply with the
    Bangla model; the default None auto-detects with the English model.

    Returns the user's transcribed spoken reply, or "[No speech detected]".
    This is the convenience tool for a full hands-free turn.
    """
    state = _require_state()
    return await anyio.to_thread.run_sync(
        functools.partial(
            _converse_impl,
            state,
            prompt_to_speak,
            voice,
            max_listen_seconds,
            language,
        )
    )


@mcp.tool()
async def list_voices() -> list[str]:
    """Return the NeuTTS voice ids available in the loaded model."""
    state = _require_state()
    _, voices = await anyio.to_thread.run_sync(_require_tts, state)
    return list(voices)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
