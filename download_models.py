#!/usr/bin/env python3
"""Pre-download the local voice models into ./models.

This script is deliberately run once during setup. The MCP server only ever
loads models from local paths, so startup has no network dependency and no
progress bars or download chatter can reach stdout (which would corrupt the
JSON-RPC stream).

Defaults:
    * Whisper: devxyasir/faster-whisper-small-int8 (~248 MB, already INT8)
    * Kokoro:  kokoro-v1.0.onnx (fp32, fast on AVX2 CPUs)
               kokoro-v1.0.int8.onnx (also fetched; select it with
               VOICE_MCP_KOKORO_MODEL)
    * Voices:  voices-v1.0.bin
    * Bangla STT: OmiKhan/bangla-asr-whisper-medium-live-ct2 (CTranslate2 INT8)
    * Bangla TTS: rhasspy/piper-voices bn/bn_BD/google/medium
                  bn_BD-google-medium.onnx (+ .onnx.json config)

Usage:
    .venv/Scripts/python.exe download_models.py
    .venv/Scripts/python.exe download_models.py --force
    .venv/Scripts/python.exe download_models.py --whisper-repo systran
    .venv/Scripts/python.exe download_models.py --skip-bangla-whisper --skip-bangla-tts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Keep Hugging Face quiet and non-interactive. These must be set before
# huggingface_hub is imported.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

WHISPER_REPOS = {
    "int8": {
        "repo_id": "devxyasir/faster-whisper-small-int8",
        "dir_name": "faster-whisper-small-int8",
        "files": (
            "config.json",
            "model.bin",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocabulary.json",
        ),
        "min_sizes": {
            "config.json": 100,
            "model.bin": 200_000_000,
            "preprocessor_config.json": 1_000,
            "tokenizer.json": 100_000,
            "vocabulary.json": 10_000,
        },
    },
    "systran": {
        "repo_id": "Systran/faster-whisper-small",
        "dir_name": "faster-whisper-small",
        "files": (
            "config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.txt",
        ),
        "min_sizes": {
            "config.json": 100,
            "model.bin": 400_000_000,
            "tokenizer.json": 100_000,
            "vocabulary.txt": 1_000,
        },
    },
}

KOKORO_DIR_NAME = "kokoro"
KOKORO_RELEASE = "model-files-v1.1"
KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    f"{KOKORO_RELEASE}"
)
# filename -> (url, minimum plausible size in bytes)
KOKORO_FILES = {
    "kokoro-v1.0.onnx": (
        f"{KOKORO_RELEASE_BASE}/kokoro-v1.0.onnx",
        300_000_000,
    ),
    "kokoro-v1.0.int8.onnx": (
        f"{KOKORO_RELEASE_BASE}/kokoro-v1.0.int8.onnx",
        90_000_000,
    ),
    "voices-v1.0.bin": (
        f"{KOKORO_RELEASE_BASE}/voices-v1.0.bin",
        20_000_000,
    ),
}

# Bangla STT: CTranslate2 checkpoint of a Whisper-medium model fine-tuned for
# Bangla (bn). Loaded with device="cpu", compute_type="int8", language="bn".
BANGLA_WHISPER_REPO_ID = "OmiKhan/bangla-asr-whisper-medium-live-ct2"
BANGLA_WHISPER_DIR_NAME = "bangla-asr-whisper-medium-live-ct2"
BANGLA_WHISPER_FILES = (
    "config.json",
    "model.bin",
    "processor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)
BANGLA_WHISPER_MIN_SIZES = {
    "config.json": 100,
    "model.bin": 300_000_000,
    "processor_config.json": 100,
    "tokenizer.json": 100_000,
    "vocabulary.json": 10_000,
}

# Bangla TTS: Piper voice bn_BD-google-medium from the rhasspy/piper-voices
# repo. The .onnx.json config must sit next to the .onnx weights.
BANGLA_TTS_REPO_ID = "rhasspy/piper-voices"
BANGLA_TTS_REPO_DIR = "bn/bn_BD/google/medium"
BANGLA_TTS_DIR_NAME = "bangla"
BANGLA_TTS_MODEL_NAME = "bn_BD-google-medium.onnx"
BANGLA_TTS_CONFIG_NAME = "bn_BD-google-medium.onnx.json"
BANGLA_TTS_MIN_SIZES = {
    BANGLA_TTS_MODEL_NAME: 20_000_000,
    BANGLA_TTS_CONFIG_NAME: 1_000,
}


def log(message: str) -> None:
    """All setup output goes to stderr, never stdout."""
    print(message, file=sys.stderr, flush=True)


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def download_file(url: str, destination: Path, min_size: int, force: bool) -> None:
    if destination.exists() and destination.stat().st_size >= min_size and not force:
        log(f"  present  {destination.name} ({human_size(destination.stat().st_size)})")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if force and partial.exists():
        partial.unlink()

    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "local-voice-mcp/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    log(f"  download {destination.name}")
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status = getattr(response, "status", 200)
            if offset and status != 206:
                # Server ignored the range request; start over.
                offset = 0
            mode = "ab" if offset else "wb"
            content_length = response.headers.get("Content-Length")
            total = int(content_length) + offset if content_length else None
            written = offset
            last_report = 0.0
            with partial.open(mode) as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    written += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 2.0:
                        last_report = now
                        if total:
                            pct = min(100, int(written * 100 / total))
                            log(
                                f"    {human_size(written)} / {human_size(total)} "
                                f"({pct}%)"
                            )
                        else:
                            log(f"    {human_size(written)}")
                handle.flush()
                os.fsync(handle.fileno())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download {url}: {exc}\n"
            f"Partial file kept at {partial} for resume."
        ) from exc

    size = partial.stat().st_size
    if size < min_size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {destination.name} is only {human_size(size)}, "
            f"expected at least {human_size(min_size)}."
        )
    if destination.exists():
        destination.unlink()
    os.replace(partial, destination)
    log(f"  saved    {destination.name} ({human_size(size)})")


def verify_whisper(target: Path, repo: dict) -> None:
    """Check files and actually load the CTranslate2 model once."""
    for name in repo["files"]:
        path = target / name
        if not path.is_file():
            raise RuntimeError(f"Missing Whisper file: {path}")
        size = path.stat().st_size
        if size < repo["min_sizes"][name]:
            raise RuntimeError(
                f"Whisper file looks truncated: {path} ({human_size(size)})"
            )
    with (target / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise RuntimeError("Whisper config.json is not a JSON object")

    from faster_whisper import WhisperModel

    started = time.perf_counter()
    model = WhisperModel(
        str(target),
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        num_workers=1,
        local_files_only=True,
    )
    del model
    log(
        "  verified Whisper INT8 load "
        f"({human_size((target / 'model.bin').stat().st_size)} weights, "
        f"{time.perf_counter() - started:.1f}s)"
    )


def verify_kokoro(kokoro_dir: Path) -> None:
    import numpy as np
    import onnxruntime as ort

    voices_path = kokoro_dir / "voices-v1.0.bin"
    with np.load(voices_path) as voices:
        names = list(voices.keys())
    if "af_heart" not in names:
        raise RuntimeError("Voice pack does not contain af_heart")

    for model_name in ("kokoro-v1.0.onnx", "kokoro-v1.0.int8.onnx"):
        model_path = kokoro_dir / model_name
        if not model_path.is_file():
            continue
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        started = time.perf_counter()
        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_names = [item.name for item in session.get_inputs()]
        del session
        log(
            f"  verified {model_name} "
            f"(inputs: {', '.join(input_names)}, "
            f"{time.perf_counter() - started:.1f}s)"
        )
    log(f"  verified {len(names)} voices")


def verify_bangla_whisper(target: Path) -> None:
    """Check files and actually load the CTranslate2 Bangla model once."""
    for name in BANGLA_WHISPER_FILES:
        path = target / name
        if not path.is_file():
            raise RuntimeError(f"Missing Bangla Whisper file: {path}")
        size = path.stat().st_size
        if size < BANGLA_WHISPER_MIN_SIZES[name]:
            raise RuntimeError(
                f"Bangla Whisper file looks truncated: {path} "
                f"({human_size(size)})"
            )
    with (target / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise RuntimeError("Bangla Whisper config.json is not a JSON object")

    from faster_whisper import WhisperModel

    started = time.perf_counter()
    model = WhisperModel(
        str(target),
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        num_workers=1,
        local_files_only=True,
    )
    del model
    log(
        "  verified Bangla Whisper INT8 load "
        f"({human_size((target / 'model.bin').stat().st_size)} weights, "
        f"{time.perf_counter() - started:.1f}s)"
    )


def verify_bangla_tts(target: Path) -> None:
    """Load the Piper bn_BD voice once to prove model + config are usable."""
    model_path = target / BANGLA_TTS_MODEL_NAME
    config_path = target / BANGLA_TTS_CONFIG_NAME
    for path in (model_path, config_path):
        if not path.is_file():
            raise RuntimeError(f"Missing Bangla TTS file: {path}")
        size = path.stat().st_size
        if size < BANGLA_TTS_MIN_SIZES[path.name]:
            raise RuntimeError(
                f"Bangla TTS file looks truncated: {path} "
                f"({human_size(size)})"
            )

    try:
        from piper_tts import PiperVoice
    except ImportError as exc:
        raise RuntimeError(
            "piper-tts is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    started = time.perf_counter()
    voice = PiperVoice.load(
        str(model_path),
        config_path=str(config_path),
        use_cuda=False,
    )
    sample_rate = int(voice.config.sample_rate)
    if sample_rate <= 0:
        raise RuntimeError(f"Piper config has invalid sample_rate: {sample_rate}")
    del voice
    log(
        f"  verified Piper bn_BD load ({sample_rate} Hz, "
        f"{time.perf_counter() - started:.1f}s)"
    )


def download_whisper(models_dir: Path, repo_choice: str, force: bool) -> Path:
    repo = WHISPER_REPOS[repo_choice]
    target = models_dir / repo["dir_name"]
    log(f"Whisper ({repo['repo_id']}) -> {target}")

    if force:
        for name in repo["files"]:
            (target / name).unlink(missing_ok=True)
    else:
        for name in repo["files"]:
            path = target / name
            if path.exists() and path.stat().st_size < repo["min_sizes"][name]:
                log(f"  removing truncated {name}")
                path.unlink()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    if not all((target / name).is_file() for name in repo["files"]):
        size_mb = (
            "~248"
            if repo_choice == "int8"
            else "~466"
        )
        log(f"  downloading from Hugging Face (one-time, {size_mb} MB)...")
        snapshot_download(
            repo_id=repo["repo_id"],
            local_dir=str(target),
            allow_patterns=list(repo["files"]),
        )
    return target


def download_kokoro(models_dir: Path, force: bool) -> Path:
    target = models_dir / KOKORO_DIR_NAME
    log(f"Kokoro-82M + voices -> {target}")
    for filename, (url, min_size) in KOKORO_FILES.items():
        download_file(url, target / filename, min_size, force)
    return target


def download_bangla_whisper(models_dir: Path, force: bool) -> Path:
    target = models_dir / BANGLA_WHISPER_DIR_NAME
    log(f"Bangla Whisper ({BANGLA_WHISPER_REPO_ID}) -> {target}")

    if force:
        for name in BANGLA_WHISPER_FILES:
            (target / name).unlink(missing_ok=True)
    else:
        for name in BANGLA_WHISPER_FILES:
            path = target / name
            if path.exists() and path.stat().st_size < BANGLA_WHISPER_MIN_SIZES[name]:
                log(f"  removing truncated {name}")
                path.unlink()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    if not all((target / name).is_file() for name in BANGLA_WHISPER_FILES):
        log("  downloading from Hugging Face (one-time, ~1.5 GB)...")
        snapshot_download(
            repo_id=BANGLA_WHISPER_REPO_ID,
            local_dir=str(target),
            allow_patterns=list(BANGLA_WHISPER_FILES),
        )
    return target


def download_bangla_tts(models_dir: Path, force: bool) -> Path:
    target = models_dir / BANGLA_TTS_DIR_NAME
    log(f"Bangla TTS Piper ({BANGLA_TTS_REPO_ID}) -> {target}")

    if force:
        for name in BANGLA_TTS_MIN_SIZES:
            (target / name).unlink(missing_ok=True)
    else:
        for name, min_size in BANGLA_TTS_MIN_SIZES.items():
            path = target / name
            if path.exists() and path.stat().st_size < min_size:
                log(f"  removing truncated {name}")
                path.unlink()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    target.mkdir(parents=True, exist_ok=True)
    for name in BANGLA_TTS_MIN_SIZES:
        destination = target / name
        if destination.is_file() and not force:
            log(
                f"  present  {name} "
                f"({human_size(destination.stat().st_size)})"
            )
            continue
        log(f"  download {name}")
        downloaded = hf_hub_download(
            repo_id=BANGLA_TTS_REPO_ID,
            filename=f"{BANGLA_TTS_REPO_DIR}/{name}",
            local_dir=str(target),
            force_download=force,
        )
        # hf_hub_download preserves the repo subpath under local_dir; the
        # server expects a flat models/bangla/ directory, so move it into
        # place (same volume -> atomic replace).
        source = Path(downloaded)
        if source.resolve() != destination.resolve():
            os.replace(source, destination)
    return target


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the local Whisper and Kokoro ONNX models.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"destination directory (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--whisper-repo",
        choices=sorted(WHISPER_REPOS),
        default="int8",
        help="Whisper checkpoint to download (default: int8)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download files even when they already exist",
    )
    parser.add_argument(
        "--skip-whisper",
        action="store_true",
        help="do not download the Whisper model",
    )
    parser.add_argument(
        "--skip-kokoro",
        action="store_true",
        help="do not download the Kokoro models and voices",
    )
    parser.add_argument(
        "--skip-bangla-whisper",
        action="store_true",
        help="do not download the Bangla Whisper STT model",
    )
    parser.add_argument(
        "--skip-bangla-tts",
        action="store_true",
        help="do not download the Bangla Piper TTS voice",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip loading the models to verify them",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models_dir = args.models_dir.expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    log(f"Models directory: {models_dir}")
    started = time.perf_counter()

    whisper_target = None
    kokoro_dir = None
    bangla_whisper_target = None
    bangla_tts_dir = None
    if not args.skip_whisper:
        repo = WHISPER_REPOS[args.whisper_repo]
        whisper_target = download_whisper(
            models_dir, args.whisper_repo, args.force
        )
        if not args.skip_verify:
            verify_whisper(whisper_target, repo)
    if not args.skip_kokoro:
        kokoro_dir = download_kokoro(models_dir, args.force)
        if not args.skip_verify:
            verify_kokoro(kokoro_dir)
    if not args.skip_bangla_whisper:
        bangla_whisper_target = download_bangla_whisper(
            models_dir, args.force
        )
        if not args.skip_verify:
            verify_bangla_whisper(bangla_whisper_target)
    if not args.skip_bangla_tts:
        bangla_tts_dir = download_bangla_tts(models_dir, args.force)
        if not args.skip_verify:
            verify_bangla_tts(bangla_tts_dir)

    elapsed = time.perf_counter() - started
    log(f"All models ready in {elapsed:.1f}s.")
    log("They are now fully local; the MCP server never touches the network.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 - setup script reports clearly
        log(f"ERROR: {error}")
        sys.exit(1)
