#!/usr/bin/env python3
"""Local low-latency voice MCP server.

Exposes four tools over MCP stdio:
    listen, speak, converse, list_voices

Models:
    * STT: Faster-Whisper Small, CTranslate2 INT8, CPU, 4 threads, Silero VAD
    * TTS: Kokoro-82M ONNX INT8, ONNX Runtime CPU, 4 intra-op threads

Everything is local and runs in memory. The server never writes model output
audio to disk.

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
import onnxruntime as ort
import sounddevice as sd
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from mcp.server.fastmcp import FastMCP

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
KOKORO_DIR = Path(
    os.environ.get("VOICE_MCP_KOKORO_DIR", str(MODELS_DIR / "kokoro"))
).expanduser()
KOKORO_INT8_PATH = KOKORO_DIR / "kokoro-v1.0.int8.onnx"
KOKORO_FP32_PATH = KOKORO_DIR / "kokoro-v1.0.onnx"
VOICES_PATH = KOKORO_DIR / "voices-v1.0.bin"

CPU_THREADS = max(1, min(8, int(os.environ.get("VOICE_MCP_CPU_THREADS", "4"))))
WHISPER_BEAM_SIZE = max(1, min(5, int(os.environ.get("VOICE_MCP_BEAM_SIZE", "1"))))
WHISPER_COMPUTE = os.environ.get("VOICE_MCP_WHISPER_COMPUTE", "int8").strip() or "int8"
WHISPER_DEVICE = os.environ.get("VOICE_MCP_WHISPER_DEVICE", "cpu").strip() or "cpu"
KOKORO_MODEL_ENV = os.environ.get("VOICE_MCP_KOKORO_MODEL", "").strip()
INPUT_DEVICE_ENV = os.environ.get("VOICE_MCP_INPUT_DEVICE", "").strip()
OUTPUT_DEVICE_ENV = os.environ.get("VOICE_MCP_OUTPUT_DEVICE", "").strip()

DEFAULT_VOICE = "af_heart"
SAMPLE_RATE_IN = 16_000
FRAME_MS = 30
MIN_SPEECH_SECONDS = 0.25

# First letter of a Kokoro voice id selects its language for the espeak G2P.
_VOICE_LANGUAGES = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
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
    "phonemizer",
    "espeakng_loader",
    "kokoro_onnx",
    "onnxruntime",
):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)

# ONNX Runtime's C++ logger: 0=verbose ... 4=fatal. 3 keeps real errors only.
ort.set_default_logger_severity(3)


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
    kokoro: Kokoro | None = None
    voices: tuple[str, ...] = ()
    kokoro_model_path: Path | None = None
    kokoro_sample_rate: int = 24_000
    kokoro_error: BaseException | None = None
    kokoro_ready: threading.Event = field(default_factory=threading.Event)
    whisper: WhisperModel | None = None
    whisper_error: BaseException | None = None
    whisper_ready: threading.Event = field(default_factory=threading.Event)


_state: AppState | None = None
_audio_lock = threading.RLock()


def _require_state() -> AppState:
    if _state is None:
        raise RuntimeError(
            "Voice models are not ready yet. The server is still starting."
        )
    return _state


def _require_kokoro(state: AppState) -> tuple[Kokoro, tuple[str, ...]]:
    if not state.kokoro_ready.is_set():
        log.info("Waiting for Kokoro to finish loading...")
        state.kokoro_ready.wait()
    if state.kokoro_error is not None:
        raise RuntimeError(
            f"Kokoro failed to load: {state.kokoro_error}"
        ) from state.kokoro_error
    if state.kokoro is None:
        raise RuntimeError("Kokoro is not available")
    return state.kokoro, state.voices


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


def _missing_model_error() -> RuntimeError:
    return RuntimeError(
        "Local voice models were not found.\n"
        f"  Whisper: {WHISPER_DIR / 'model.bin'}\n"
        f"  Kokoro:  {KOKORO_FP32_PATH} (or {KOKORO_INT8_PATH})\n"
        f"  Voices:  {VOICES_PATH}\n"
        "Run download_models.py with this project's Python before starting "
        "the server."
    )


def _select_kokoro_model() -> Path:
    """Pick the Kokoro graph to load.

    On the target i3-10100 (AVX2, no VNNI), the fp32 graph is dramatically
    faster than the INT8 QDQ graph: ~0.48 RTF versus ~4.0 RTF for the same
    audio. The fp32 graph still keeps total process memory under 1.5 GB. The
    INT8 graph remains supported through VOICE_MCP_KOKORO_MODEL.
    """
    if KOKORO_MODEL_ENV:
        candidate = Path(KOKORO_MODEL_ENV).expanduser()
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        if not candidate.is_file():
            raise RuntimeError(
                f"VOICE_MCP_KOKORO_MODEL points to a missing file: {candidate}"
            )
        return candidate
    if KOKORO_FP32_PATH.is_file():
        return KOKORO_FP32_PATH
    if KOKORO_INT8_PATH.is_file():
        return KOKORO_INT8_PATH
    raise _missing_model_error()


def _make_kokoro_session(model_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _load_kokoro(model_path: Path) -> Kokoro:
    session = _make_kokoro_session(model_path)
    # Kokoro.from_session reads the path from a private attribute that its own
    # create_session() sets. We construct the session ourselves to cap ONNX
    # Runtime's thread count, so provide the same attribute.
    try:
        session._model_path = str(model_path)  # type: ignore[attr-defined]
        return Kokoro.from_session(session, str(VOICES_PATH))
    except AttributeError:
        # Fallback for a future version that hides the attribute: use the
        # same private initializer the public constructor uses.
        kokoro = Kokoro.__new__(Kokoro)
        kokoro._setup(
            session=session,
            model_path=str(model_path),
            voices_path=str(VOICES_PATH),
            espeak_config=None,
            vocab_config=None,
        )
        return kokoro


def _warm_up_tts(state: AppState) -> None:
    if state.kokoro is None:
        return
    started = time.perf_counter()
    voice = DEFAULT_VOICE if DEFAULT_VOICE in state.voices else state.voices[0]
    try:
        state.kokoro.create(
            "Hello, this is a warm-up.",
            voice=voice,
            speed=1.0,
            lang=_voice_language(voice),
        )
    except Exception:
        log.warning("Kokoro warm-up failed; TTS may still work", exc_info=True)
    log.info("TTS warm-up finished in %.2fs", time.perf_counter() - started)


def _load_kokoro_into(state: AppState) -> None:
    if not VOICES_PATH.is_file():
        raise _missing_model_error()
    kokoro_model_path = _select_kokoro_model()

    log.info("Loading Kokoro-82M (%s)...", kokoro_model_path.name)
    started = time.perf_counter()
    kokoro = _load_kokoro(kokoro_model_path)
    voices = tuple(kokoro.get_voices())
    if not voices:
        raise RuntimeError("Kokoro voice pack is empty")
    log.info(
        "Kokoro loaded in %.1fs (%d voices)",
        time.perf_counter() - started,
        len(voices),
    )
    state.kokoro = kokoro
    state.voices = voices
    state.kokoro_model_path = kokoro_model_path
    _warm_up_tts(state)
    log.info("Kokoro is ready")


def _warm_up_stt(state: AppState) -> None:
    if state.whisper is None:
        return
    started = time.perf_counter()
    # No _audio_lock here: a waiting `listen` holds that lock while it waits
    # for whisper_ready, and this thread sets that event.
    try:
        if state.kokoro is not None and state.voices:
            voice = (
                DEFAULT_VOICE
                if DEFAULT_VOICE in state.voices
                else state.voices[0]
            )
            warm_audio, warm_rate = state.kokoro.create(
                "Hello, this is a warm-up.",
                voice=voice,
                speed=1.0,
                lang=_voice_language(voice),
            )
            stt_audio = _resample_linear(
                np.asarray(warm_audio, dtype=np.float32),
                warm_rate,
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


def _load_models_background(state: AppState) -> None:
    try:
        with _quiet_stdout():
            _load_kokoro_into(state)
    except Exception as error:
        state.kokoro_error = error
        log.exception("Kokoro failed to load; speak/list_voices will fail")
    finally:
        state.kokoro_ready.set()

    try:
        with _quiet_stdout():
            _load_whisper_into(state)
    except Exception as error:
        state.whisper_error = error
        log.exception("Whisper loader crashed; listen/converse will fail")
    finally:
        state.whisper_ready.set()


def load_models() -> AppState:
    """Load both models synchronously (used by test_audio.py)."""
    state = AppState()
    _load_kokoro_into(state)
    state.kokoro_ready.set()
    _load_whisper_into(state)
    if state.whisper_error is not None:
        raise RuntimeError(
            f"Whisper failed to load: {state.whisper_error}"
        ) from state.whisper_error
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
    """Split prose into sentence-sized synthesis chunks."""
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", text)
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
    prefix = voice.split("_", 1)[0].lower()
    return _VOICE_LANGUAGES.get(prefix[:1], "en-us") if prefix else "en-us"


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
    state: AppState, text: str, voice: str, speed: float
) -> tuple[np.ndarray, int]:
    kokoro, _ = _require_kokoro(state)
    audio, sample_rate = kokoro.create(
        text,
        voice=voice,
        speed=speed,
        lang=_voice_language(voice),
    )
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def _speak_impl(state: AppState, text: str, voice: str, speed: float) -> str:
    with _audio_lock, _quiet_stdout():
        cleaned = clean_markdown(text)
        if not cleaned:
            return "Nothing to speak."

        _, voices = _require_kokoro(state)
        voice = (voice or DEFAULT_VOICE).strip()
        if voice not in voices:
            available = ", ".join(voices)
            raise ValueError(
                f"Unknown voice {voice!r}. Available voices: {available}"
            )
        try:
            speed = float(speed)
        except (TypeError, ValueError) as error:
            raise ValueError("speed must be a number between 0.5 and 2.0") from error
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")

        chunks = _split_for_speech(cleaned)
        log.info(
            "Speaking %d characters in %d chunk(s) with %s at %.2fx",
            len(cleaned),
            len(chunks),
            voice,
            speed,
        )

        # Synthesize the next sentence while the current one is playing. This
        # keeps time-to-first-audio the same but removes most of the synth time
        # from the total for multi-sentence replies.
        pipelined: queue.Queue[
            tuple[int, np.ndarray, int, float] | BaseException | None
        ] = queue.Queue()

        def _synthesis_worker() -> None:
            try:
                for chunk_index, chunk in enumerate(chunks, start=1):
                    started = time.perf_counter()
                    audio, sample_rate = _synthesize(
                        state, chunk, voice, speed
                    )
                    pipelined.put(
                        (
                            chunk_index,
                            audio,
                            sample_rate,
                            time.perf_counter() - started,
                        )
                    )
            except BaseException as error:  # surface worker failures
                pipelined.put(error)
            finally:
                pipelined.put(None)

        worker = threading.Thread(
            target=_synthesis_worker,
            name="tts-synthesizer",
            daemon=True,
        )
        worker.start()
        while True:
            item = pipelined.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            index, audio, sample_rate, synthesis_seconds = item
            audio_seconds = audio.size / sample_rate if sample_rate else 0.0
            log.info(
                "Chunk %d/%d ready: %.2fs audio synthesized in %.2fs; playing",
                index,
                len(chunks),
                audio_seconds,
                synthesis_seconds,
            )
            _play_audio(audio, sample_rate)
        worker.join(timeout=1.0)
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

        whisper = _require_whisper(state)
        transcription_started = time.perf_counter()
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
) -> str:
    with _audio_lock, _quiet_stdout():
        response = _speak_impl(state, prompt_to_speak, voice, 1.0)
        if response != "Spoken successfully.":
            return "[No speech detected]"
        # Let the speaker output and room echo decay before opening the mic.
        time.sleep(0.3)
        return _listen_impl(state, max_listen_seconds, 1.5, None)


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "local-voice",
    instructions=(
        "Local speech tools. Use listen to capture the user's spoken input, "
        "speak to read a reply aloud, and converse for a single spoken "
        "prompt-and-reply turn. All audio stays on this machine."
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
    language to an ISO code such as "en" to skip auto-detection.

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
async def speak(
    text: str,
    voice: str = "af_heart",
    speed: float = 1.0,
) -> str:
    """Read text aloud through the default speakers.

    Markdown is cleaned first. Long text is split into sentence-sized chunks
    that are synthesized and played sequentially, then the call blocks until
    playback finishes. voice is a Kokoro voice id from list_voices; speed is
    0.5 to 2.0.
    """
    state = _require_state()
    return await anyio.to_thread.run_sync(
        functools.partial(_speak_impl, state, text, voice, speed)
    )


@mcp.tool()
async def converse(
    prompt_to_speak: str,
    voice: str = "af_heart",
    max_listen_seconds: int = 15,
) -> str:
    """Speak a prompt, pause briefly for echo to decay, then listen once.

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
        )
    )


@mcp.tool()
async def list_voices() -> list[str]:
    """Return the Kokoro voice ids available in the loaded voice pack."""
    state = _require_state()
    _, voices = await anyio.to_thread.run_sync(_require_kokoro, state)
    return list(voices)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
