#!/usr/bin/env python3
"""Standalone verification for microphone, STT, TTS, and speaker playback.

Run this before wiring the MCP server into a harness:

    .venv/Scripts/python.exe test_audio.py

It loads the same models server.py uses, synthesizes a known sentence,
transcribes it back (STT round-trip without a microphone), plays audio through
the default speaker, and optionally records a live microphone sample.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import sounddevice as sd

import server


def line(message: str = "") -> None:
    print(message, flush=True)


def show_audio_devices() -> None:
    line("Audio devices")
    line("-" * 72)
    try:
        devices = sd.query_devices()
        for index, device in enumerate(devices):
            line(
                f"[{index}] {device['name']} | in={device['max_input_channels']} "
                f"out={device['max_output_channels']} "
                f"rate={int(device['default_samplerate'])}"
            )
        line("")
        line(f"Default input : {sd.query_devices(kind='input')['name']}")
        line(f"Default output: {sd.query_devices(kind='output')['name']}")
    except Exception as error:  # noqa: BLE001 - diagnostics script
        line(f"WARNING: could not query audio devices: {error}")
    line("")


def transcribe_direct(
    state: server.AppState, audio_16k: np.ndarray
) -> tuple[str, float, str]:
    if state.whisper is None:
        raise RuntimeError("Whisper model is not loaded")
    started = time.perf_counter()
    segments, info = state.whisper.transcribe(
        audio_16k,
        beam_size=server.WHISPER_BEAM_SIZE,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=True,
    )
    text = " ".join(
        segment.text.strip() for segment in segments if segment.text.strip()
    ).strip()
    return text, time.perf_counter() - started, info.language


def transcribe_bangla_direct(
    state: server.AppState, audio_16k: np.ndarray
) -> tuple[str, float, str]:
    if state.whisper_bn is None:
        raise RuntimeError(
            "Bangla Whisper model is not loaded "
            f"(error: {state.whisper_bn_error})"
        )
    started = time.perf_counter()
    segments, info = state.whisper_bn.transcribe(
        audio_16k,
        language="bn",
        beam_size=server.BANGLA_WHISPER_BEAM_SIZE,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=True,
    )
    text = " ".join(
        segment.text.strip() for segment in segments if segment.text.strip()
    ).strip()
    return text, time.perf_counter() - started, info.language


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default=server.DEFAULT_VOICE)
    parser.add_argument(
        "--no-playback",
        action="store_true",
        help="synthesize but do not send audio to the speakers",
    )
    parser.add_argument(
        "--skip-mic",
        action="store_true",
        help="skip the live microphone recording test",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="only load the models and list voices",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=6,
        help="microphone capture limit (default: 6)",
    )
    parser.add_argument(
        "--save-wav",
        default=None,
        help="optional path to save the synthesized test sentence as WAV",
    )
    parser.add_argument(
        "--bangla",
        action="store_true",
        help=(
            "also run the Bangla Piper bn_BD -> Bangla Whisper round-trip "
            "in addition to the English checks"
        ),
    )
    args = parser.parse_args(argv)

    show_audio_devices()

    line("Loading models once (this is what server startup pays)...")
    load_started = time.perf_counter()
    state = server.load_models()
    load_seconds = time.perf_counter() - load_started
    line(f"Models ready in {load_seconds:.2f}s")
    line(f"Voices: {len(state.voices)} (e.g. {', '.join(state.voices[:8])})")
    line(f"TTS model: {server.NEUTTS_REPO}")
    line(f"Whisper model: {server.WHISPER_DIR.name}")
    bangla_stt = "ready" if state.whisper_bn is not None else f"NOT LOADED ({state.whisper_bn_error})"
    bangla_tts = "ready" if state.piper_bn is not None else f"NOT LOADED ({state.piper_bn_error})"
    line(f"Bangla Whisper model: {server.BANGLA_WHISPER_DIR.name} — {bangla_stt}")
    line(
        f"Bangla TTS model: {server.BANGLA_TTS_VOICE_ID} "
        f"@ {state.piper_bn_sample_rate} Hz — {bangla_tts}"
    )
    line("")

    if args.models_only:
        line("Models-only check passed.")
        return 0

    if args.voice not in state.voices:
        line(f"ERROR: voice {args.voice!r} is not in the voice pack.")
        line(f"Try one of: {', '.join(state.voices[:12])}")
        return 1

    failures = 0

    # --- TTS synthesis + playback -----------------------------------------
    tts_text = (
        "Hello! This is the local voice test. "
        "The quick brown fox jumps over the lazy dog."
    )
    line("TTS synthesis")
    line("-" * 72)
    try:
        tts_started = time.perf_counter()
        audio, sample_rate = server._synthesize(
            state, tts_text, args.voice, 1.0
        )
        tts_seconds = time.perf_counter() - tts_started
        duration = audio.size / sample_rate
        line(
            f"OK: {duration:.2f}s of audio at {sample_rate} Hz "
            f"synthesized in {tts_seconds:.2f}s "
            f"(RTF {tts_seconds / duration:.2f})"
        )
        if args.save_wav:
            import soundfile as sf

            sf.write(args.save_wav, audio, sample_rate)
            line(f"Saved WAV to {args.save_wav}")
        if not args.no_playback:
            line("Playing through the default speaker...")
            server._play_audio(audio, sample_rate)
            line("Playback finished.")
    except Exception as error:  # noqa: BLE001
        failures += 1
        line(f"FAIL: TTS/playback: {error}")
    line("")

    # --- STT round-trip (no microphone involved) --------------------------
    line("STT round-trip")
    line("-" * 72)
    try:
        probe_text = "The quick brown fox jumps over the lazy dog."
        probe_audio, probe_rate = server._synthesize(
            state, probe_text, args.voice, 1.0
        )
        probe_16k = server._resample_linear(
            probe_audio, probe_rate, server.SAMPLE_RATE_IN
        )
        transcript, stt_seconds, detected_language = transcribe_direct(
            state, probe_16k
        )
        line(f"Input  : {probe_text}")
        line(f"Output : {transcript or '(empty)'}")
        line(
            f"OK: transcribed in {stt_seconds:.2f}s "
            f"(detected language: {detected_language})"
        )
        if not transcript:
            failures += 1
            line("FAIL: STT returned an empty transcript for synthesized speech")
    except Exception as error:  # noqa: BLE001
        failures += 1
        line(f"FAIL: STT round-trip: {error}")
    line("")

    # --- Bangla round-trip (Piper bn_BD -> Bangla Whisper) ------------------
    if args.bangla:
        line("Bangla round-trip (Piper bn_BD -> Bangla Whisper)")
        line("-" * 72)
        try:
            bn_text = "আসসালামু আলাইকুম, এটি একটি স্থানীয় ভয়েস পরীক্ষা।"
            bn_started = time.perf_counter()
            bn_audio, bn_rate = server._synthesize_bangla(state, bn_text)
            bn_seconds = time.perf_counter() - bn_started
            bn_duration = bn_audio.size / bn_rate if bn_rate else 0.0
            line(
                f"OK: {bn_duration:.2f}s of audio at {bn_rate} Hz "
                f"synthesized in {bn_seconds:.2f}s"
            )
            if not args.no_playback:
                line("Playing Bangla sample through the default speaker...")
                server._play_audio(bn_audio, bn_rate)
                line("Bangla playback finished.")
            bn_16k = server._to_16k_mono(bn_audio, bn_rate)
            transcript, stt_seconds, detected = transcribe_bangla_direct(
                state, bn_16k
            )
            line(f"Input  : {bn_text}")
            line(f"Output : {transcript or '(empty)'}")
            line(
                f"OK: transcribed in {stt_seconds:.2f}s "
                f"(detected language: {detected})"
            )
            if not transcript:
                failures += 1
                line("FAIL: Bangla STT returned an empty transcript")
            elif not server._is_bangla(transcript):
                failures += 1
                line("FAIL: Bangla STT output is not in Bangla script")
        except Exception as error:  # noqa: BLE001
            failures += 1
            line(f"FAIL: Bangla round-trip: {error}")
        line("")

    # --- Live microphone ---------------------------------------------------
    if args.skip_mic:
        line("Microphone test skipped.")
    else:
        line("Microphone capture")
        line("-" * 72)
        line(f"Speak now; recording stops after silence or {args.seconds}s.")
        try:
            transcript = server._listen_impl(state, args.seconds, 1.5, None)
            if transcript == "[No speech detected]":
                line("Result: no speech detected (microphone opened correctly).")
            else:
                line(f"Transcript: {transcript}")
        except Exception as error:  # noqa: BLE001
            failures += 1
            line(f"FAIL: microphone/STT: {error}")
    line("")

    if failures:
        line(f"{failures} check(s) failed.")
        return 1
    line("All audio checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.exit(130)
