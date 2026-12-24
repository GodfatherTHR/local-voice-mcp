# Local Voice MCP

A fully local, low-latency **bilingual (English + Bangla)** speech layer for
any MCP client. The agent can hear you through the default microphone and
answer through the default speakers, using:

- **English STT:** Faster-Whisper Small, CTranslate2 **INT8**, CPU with 4
  threads and Silero VAD
- **Bangla STT:** `OmiKhan/bangla-asr-whisper-medium-live-ct2`, CTranslate2
  **INT8** on CPU (4 threads, `language="bn"`, `beam_size=1`), 16 kHz mono
  audio normalized with `librosa`
- **English TTS:** NeuTTS Mini 1 (`neuphonic/neutts-mini-1`, GGUF on CPU,
  streaming)
- **Bangla TTS:** Piper `bn_BD-google-medium` (`rhasspy/piper-voices`), ONNX
  on CPU via `piper-tts` — no GPU, no PyTorch anywhere
- **Transport:** MCP **stdio** (`mcp[cli]` / FastMCP)

No audio leaves this machine, and the server never writes audio to disk.
`speak` auto-routes text containing Bangla script (`[\u0980-\u09FF]`) to
Piper bn_BD, and everything else to English NeuTTS. Missing Bangla models
never block the English tools.

Landing page: <https://godfatherthr.github.io/local-voice-mcp/>

## Model choices, measured on the target i3-10100

The specification allows either Kokoro graph (`kokoro-v1.0.int8.onnx` **or**
`kokoro-v1.0.onnx`) and either Whisper INT8 checkpoint. On this exact CPU
(Intel i3-10100, AVX2, no VNNI), the measurements were decisive:

| Engine | Variant | Result on this machine |
| --- | --- | --- |
| Kokoro | `kokoro-v1.0.int8.onnx` (114 MB) | ~3.8-4.2x real-time (slow) |
| Kokoro | `kokoro-v1.0.onnx` fp32 (326 MB) | **~0.48-0.50x real-time (default)** |
| Whisper | `devxyasir/faster-whisper-small-int8` (248 MB) | RTF ~0.46-0.8, **default** |
| Whisper | `Systran/faster-whisper-small` (461 MB) | RTF ~0.58+, slower cold load |

The fp32 Kokoro graph is roughly **eight times faster** than the INT8 QDQ graph
on this CPU while keeping total RSS under the 1.5 GB budget. The downloader
fetches both graphs; the server defaults to fp32 and you can switch to INT8 at
any time with `VOICE_MCP_KOKORO_MODEL`.

Whisper stays `compute_type="int8"` as specified. The downloader fetches the
already-quantized 248 MB checkpoint, which halves cold disk reads and is a
little faster than converting the 461 MB Systran checkpoint at load time.

| Resource | Measured |
| --- | --- |
| RSS after both models load | ~857 MB |
| RSS after TTS + STT work | ~945 MB |
| Disk for downloaded models | ~716 MB (Whisper 248 + Kokoro fp32 326 + Kokoro INT8 114 + voices 28) |
| MCP handshake | ~2 seconds |
| Models ready (warm OS cache) | ~3-10 seconds |
| Cold model read on the test machine's HDD | tens of seconds |

## Project layout

```
local-voice-mcp/
  server.py            FastMCP server: listen / listen_bangla / speak / converse / list_voices
  download_models.py   One-time downloader (writes ./models, verifies each model)
  test_audio.py        Standalone mic / STT / TTS / speaker verification
  requirements.txt     Pinned dependencies (Python 3.12)
  commands/
    voice.md           /voice — English hands-free loop
    bn-voice.md        /bn-voice — Bangla hands-free loop
  models/              Created by download_models.py (gitignored)
    faster-whisper-small-int8/          English STT (CTranslate2 INT8)
    kokoro/                              Legacy Kokoro download (unused by server.py)
      kokoro-v1.0.onnx
      kokoro-v1.0.int8.onnx
      voices-v1.0.bin
    bangla-asr-whisper-medium-live-ct2/ Bangla STT (CTranslate2 INT8)
    bangla/                             Bangla TTS (Piper)
      bn_BD-google-medium.onnx
      bn_BD-google-medium.onnx.json
```

## Setup (Windows PowerShell)

Python 3.12 is recommended. From this directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
.\.venv\Scripts\python.exe test_audio.py
```

`download_models.py` downloads the models once and verifies them by actually
loading the CTranslate2 models and the ONNX graphs (English Whisper, Bangla
Whisper, Bangla Piper). It logs to stderr only and resumes partial downloads.
Use `--skip-bangla-whisper` / `--skip-bangla-tts` to fetch only the pieces
you need; `--force` re-downloads.

`test_audio.py` loads the same models `server.py` uses, lists audio devices,
synthesizes a sentence, plays it, transcribes it back without a microphone,
and (unless `--skip-mic`) records a short microphone sample. `--bangla` adds
a Piper bn_BD → Bangla Whisper round-trip. Useful flags:

```powershell
.\.venv\Scripts\python.exe test_audio.py --models-only
.\.venv\Scripts\python.exe test_audio.py --no-playback --skip-mic
.\.venv\Scripts\python.exe test_audio.py --save-wav test.wav
```

### Setup (macOS / Linux)

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python download_models.py
./.venv/bin/python test_audio.py
```

## MCP tools

| Tool | Arguments | Behavior |
| --- | --- | --- |
| `listen` | `max_duration_seconds=15`, `silence_timeout=1.5`, `language=None` | Records 16 kHz mono from the default (or configured) mic, waits for speech onset, stops after `silence_timeout` seconds of silence or at the max duration, transcribes in memory with English Faster-Whisper, and returns the text. `language="bn"` routes to the Bangla model. Returns `[No speech detected]` when silent. |
| `listen_bangla` | `max_duration_seconds=20`, `silence_timeout=1.2` | Same capture as `listen`, transcribed with the Bangla Whisper model (`language="bn"`, `beam_size=1`, CPU INT8). Use this for clean Bangla transcripts in বাংলা script. |
| `speak` | `text`, `voice="amelia"`, `speed=1.0` | Strips Markdown, splits into sentence-sized chunks, streams each chunk to the speaker as it is synthesized, and blocks until playback finishes. **Auto-routing:** text containing Bangla script (`[\u0980-\u09FF]`) is spoken by Piper bn_BD (female `speaker_id=15` by default; override with `VOICE_MCP_BANGLA_SPEAKER_ID`, `voice` ignored); anything else uses the NeuTTS `voice`. Returns `Spoken successfully.` |
| `converse` | `prompt_to_speak`, `voice="amelia"`, `max_listen_seconds=15`, `language=None` | Speaks the prompt (same auto-routing as `speak`), waits 0.3 s for echo to decay, then records and returns the reply transcript. `language="bn"` transcribes the reply with the Bangla model. |
| `list_voices` | none | Returns the NeuTTS English voice IDs. The Bangla voice `bn_BD-google-medium` is selected automatically by Bangla script — no need to pass it as `voice`. |

Capture-side endpointing uses an adaptive RMS noise floor, then Faster-Whisper
runs its bundled Silero VAD (`vad_filter=True`) on the captured buffer. All
audio operations are serialized by an internal lock, so the microphone never
records the agent's own playback during a turn.

The server instructions tell the agent: whenever you are spoken to in Bangla,
reply in Bangladeshi Bangla script (বাংলা লিপি) — never Banglish.

Example agent prompts:

- "Use `listen` to hear my request, then answer me with `speak`."
- "Use `listen_bangla` to hear me, then answer in Bangla script with `speak`."
- "Start a hands-free turn: call `converse` with 'What should we work on?'"
- "Read the last summary aloud with `speak`."
- "Call `list_voices` and let me pick a different English voice."

## Command Code (cmdc) setup

Command Code uses the fast `cmdc` CLI. Add the server once at user scope so it
is available in every project:

```powershell
cmdc mcp add --scope user --env "VOICE_MCP_INPUT_DEVICE=2" local-voice -- "F:\kofas-mcp\local-voice-mcp\.venv\Scripts\python.exe" "F:\kofas-mcp\local-voice-mcp\server.py"
```

Verify it is registered:

```powershell
cmdc mcp get local-voice
cmdc mcp list
```

The equivalent entry in `~/.commandcode/mcp.json` is:

```json
{
  "mcpServers": {
    "local-voice": {
      "transport": "stdio",
      "enabled": true,
      "command": "F:\\kofas-mcp\\local-voice-mcp\\.venv\\Scripts\\python.exe",
      "args": [
        "F:\\kofas-mcp\\local-voice-mcp\\server.py"
      ],
      "env": {
        "VOICE_MCP_INPUT_DEVICE": "2"
      }
    }
  }
}
```

This machine's OS default input (`Microphone (Iriun Webcam)`) produced only
silence. Device 2 is `Microphone (WO Mic Device)`, the live input. If you use a
different microphone, run `test_audio.py`, find its index or name, and update
`VOICE_MCP_INPUT_DEVICE`. The Realtek WDM-KS inputs opened but did not deliver
audio frames on this machine, so use MME/DirectSound/WASAPI devices.

Start a new Command Code session (or restart the app) so it picks up the new
server, then run `/mcp` to confirm the connection. The tools appear as
`mcp__local-voice__listen`, `mcp__local-voice__listen_bangla`,
`mcp__local-voice__speak`, `mcp__local-voice__converse`, and
`mcp__local-voice__list_voices`. Command Code discovers and calls them from
natural language, for example: "Call listen with a 10 second limit, then
answer me with speak."

### Start talking: `/voice`

A user-level custom command is installed at
`~/.commandcode/commands/voice.md`; the canonical copy is included in this repo
at `commands/voice.md`. In a new session, type:

```text
/voice
```

It tells the agent to run the hands-free loop: `listen` for 20 seconds, answer
in 2-3 short lines, always `speak` those lines at speed 1.15, then listen
again. Say "stop" to end it. You
can also start without the shortcut by saying: "Use the local-voice MCP
server: listen, answer me out loud, then listen again."

### Start talking in Bangla: `/bn-voice`

The Bangla sibling of `/voice`, installed at
`~/.commandcode/commands/bn-voice.md` (canonical copy at
`commands/bn-voice.md` in this repo). Type:

```text
/bn-voice
```

It runs the same hands-free loop with Bangla ears and mouth: `listen_bangla`
for 20 seconds, answers in Bangladeshi Bangla script (বাংলা লিপি — never
Banglish) in 2-3 short lines, always `speak` those lines (the server routes
Bangla script to Piper bn_BD automatically), then listens again. Say
"বিদায়" or "stop" to end it. Running `download_models.py` once fetches both
Bangla models. The server loads the English models + Piper bn_BD once at
startup and never touches the network; Bangla Whisper-medium loads lazily on
the first `listen_bangla` call (its load peak can fail next to the resident
English models on a tight machine) and then stays resident.

If you use a different microphone or output, add `VOICE_MCP_INPUT_DEVICE` or
`VOICE_MCP_OUTPUT_DEVICE` at add time or in the JSON. `test_audio.py` prints
every device index and name; the server accepts either an index or a unique
part of the name. Prefer MME/DirectSound/WASAPI devices; the WDM-KS devices on
this machine opened but delivered no audio frames.

### Website

The landing page lives in `docs/` and is plain HTML/CSS/JS with no build step.
Open `docs/index.html` directly, or serve it with
`python -m http.server -d docs`. To publish it, set GitHub Pages to the `main`
branch with `/docs` as the source.

## Other MCP clients

Use the absolute path to the virtual environment's Python and to `server.py`:

```text
Command: F:\kofas-mcp\local-voice-mcp\.venv\Scripts\python.exe
Args:    F:\kofas-mcp\local-voice-mcp\server.py
```

No `cwd` is required; the server finds `models/` relative to its own file.

### Claude Desktop

Edit `%APPDATA%\Claude\claude_desktop_config.json` (quit it fully from the tray
first, then restart):

```json
{
  "mcpServers": {
    "local-voice": {
      "command": "F:\\kofas-mcp\\local-voice-mcp\\.venv\\Scripts\\python.exe",
      "args": [
        "F:\\kofas-mcp\\local-voice-mcp\\server.py"
      ],
      "env": {
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "4",
        "VOICE_MCP_INPUT_DEVICE": "2"
      }
    }
  }
}
```

### Cursor / Windsurf (`mcp.json`)

Project-level Cursor config (`.cursor/mcp.json`) or the equivalent global MCP
settings UI:

```json
{
  "mcpServers": {
    "local-voice": {
      "command": "F:\\kofas-mcp\\local-voice-mcp\\.venv\\Scripts\\python.exe",
      "args": [
        "F:\\kofas-mcp\\local-voice-mcp\\server.py"
      ],
      "env": {
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "4",
        "VOICE_MCP_INPUT_DEVICE": "2"
      }
    }
  }
}
```

For Windsurf, use the same server through its MCP settings UI or its
`mcp_config.json`.

### Cline

Open the Cline MCP Servers panel and add a stdio server, or paste:

```json
{
  "mcpServers": {
    "local-voice": {
      "command": "F:\\kofas-mcp\\local-voice-mcp\\.venv\\Scripts\\python.exe",
      "args": [
        "F:\\kofas-mcp\\local-voice-mcp\\server.py"
      ],
      "env": {
        "VOICE_MCP_INPUT_DEVICE": "2"
      },
      "disabled": false,
      "autoApprove": []
    }
  }
}
```

### Continue

In `~/.continue/config.yaml`:

```yaml
mcpServers:
  - name: local-voice
    command: F:\kofas-mcp\local-voice-mcp\.venv\Scripts\python.exe
    args:
      - F:\kofas-mcp\local-voice-mcp\server.py
    env:
      HF_HUB_DISABLE_PROGRESS_BARS: "1"
      OMP_NUM_THREADS: "4"
      VOICE_MCP_INPUT_DEVICE: "2"
```

### Generic stdio harness

```json
{
  "name": "local-voice",
  "type": "stdio",
  "command": "F:\\kofas-mcp\\local-voice-mcp\\.venv\\Scripts\\python.exe",
  "args": [
    "F:\\kofas-mcp\\local-voice-mcp\\server.py"
  ],
  "env": {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "OMP_NUM_THREADS": "4",
    "VOICE_MCP_INPUT_DEVICE": "2"
  }
}
```

## Tuning

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOICE_MCP_CPU_THREADS` | `4` | CTranslate2 and ONNX Runtime thread cap |
| `VOICE_MCP_BEAM_SIZE` | `1` | Whisper beam size (1 = fastest, 5 = most accurate) |
| `VOICE_MCP_WHISPER_COMPUTE` | `int8` | CTranslate2 compute type. `int8_float32` is ~20% faster on this AVX2 CPU while keeping INT8 weights. |
| `VOICE_MCP_WHISPER_DEVICE` | `cpu` | CTranslate2 device. Set `cuda` for GPU transcription (needs the CUDA 12 / cuDNN 9 runtime). |
| `VOICE_MCP_KOKORO_MODEL` | fp32 graph | Full path to a Kokoro ONNX file. Point this at `kokoro-v1.0.int8.onnx` to use INT8 (much slower on this CPU). |
| `VOICE_MCP_INPUT_DEVICE` | OS default | Input index or device-name substring |
| `VOICE_MCP_OUTPUT_DEVICE` | OS default | Output index or device-name substring |
| `VOICE_MCP_MODELS_DIR` | `./models` | Root model directory |
| `VOICE_MCP_WHISPER_DIR` | auto | Whisper model directory |
| `VOICE_MCP_KOKORO_DIR` | `./models/kokoro` | Kokoro + voices directory |
| `VOICE_MCP_BANGLA_WHISPER_DIR` | `./models/bangla-asr-whisper-medium-live-ct2` | Bangla Whisper (CTranslate2 INT8) directory |
| `VOICE_MCP_BANGLA_TTS_DIR` | `./models/bangla` | Piper bn_BD directory (`bn_BD-google-medium.onnx` + `.onnx.json`) |
| `VOICE_MCP_BANGLA_SPEAKER_ID` | `15` | Piper bn_BD speaker id 0-15 (15 = female, confirmed by ear) |

### GPU

The defaults target CPU. Where a CUDA GPU is available:

- **Whisper**: set `VOICE_MCP_WHISPER_DEVICE=cuda` and
  `VOICE_MCP_WHISPER_COMPUTE=float16`, and point `VOICE_MCP_WHISPER_DIR` at a
  larger CTranslate2 model (for example `large-v3`) for better accuracy.
- **Kokoro**: install `onnxruntime-gpu` instead of `onnxruntime`; kokoro-onnx
  passes every available execution provider to ONNX Runtime, so CUDA is used
  automatically. `ONNX_PROVIDER` can force a specific provider.

## Startup, stdout, and the slow-disk design

MCP stdio carries JSON-RPC over stdout. Anything printed there corrupts the
protocol. This project:

- sends all logs to **stderr**;
- sets `HF_HUB_DISABLE_PROGRESS_BARS=1` and `HF_HUB_DISABLE_TELEMETRY=1`
  before importing Hugging Face libraries;
- downloads models only in the standalone setup script;
- wraps model loading and every audio tool in a stdout-to-stderr redirect as a
  safety net;
- loads from local paths with `local_files_only=True`, so runtime never touches
  the network.

Both models are loaded **exactly once per server process, at startup, in a
background loader**. The MCP handshake completes in about two seconds instead
of waiting for hundreds of megabytes of weights on a slow HDD. Readiness
events gate the tools: `speak` and `list_voices` wait for Kokoro, and
`listen`/`converse` wait for Whisper if they arrive during startup. No tool
call ever initializes a model; it only waits for the in-flight startup load.
Once the models are warm in the OS cache, later server launches initialize in
about 3-10 seconds. Inside a live MCP session the server stays warm for the
whole session, so only the first tool call after startup can wait. For
multi-sentence replies, `speak` now synthesizes the next sentence while the
current one is playing, reducing total spoken-response time.

## Troubleshooting

**The server connects, but the first `listen` or `speak` waits.**
That is the background model load. Later calls are immediate. Check the
harness's MCP stderr log for load timings.

**`[No speech detected]`**
- Confirm the right input device. This machine's OS default is
  `Microphone (Iriun Webcam)`, which captured silence; the included Command
  Code config uses `VOICE_MCP_INPUT_DEVICE=2` (`Microphone (WO Mic Device)`).
  Make sure the WO Mic phone app is connected and active. If you use another
  mic, run `test_audio.py` and set `VOICE_MCP_INPUT_DEVICE` to its index or
  name.
- Speak within `max_duration_seconds` and pause for `silence_timeout` at the
  end.
- Increase the OS microphone gain. The capture threshold adapts to the room
  noise floor but needs audible speech.

**No sound**
- Check `VOICE_MCP_OUTPUT_DEVICE`; this machine defaults to
  `Realtek HD Audio 2nd output`.
- Run `test_audio.py` and listen for the test sentence.
- Close apps that hold the endpoint in exclusive mode.

**`PortAudioError` / device errors**
- Close meeting apps, OBS, DAWs, or anything using exclusive mode.
- The recorder falls back to the device's native rate and resamples to 16 kHz;
  playback resamples from 24 kHz if the endpoint only opens at 44.1/48 kHz.

**Models missing**
```
RuntimeError: Local voice models were not found.
```
Run `.\.venv\Scripts\python.exe download_models.py` again. The downloader
resumes partial files and verifies each model.

**Voice not found**
- Call `list_voices` and use an exact ID. The default `af_heart` is American
  English. The first letter of a voice ID selects the language: `a*` en-US,
  `b*` en-GB, `e*` Spanish, `f*` French, `i*` Italian, `p*` Portuguese,
  `h*` Hindi, `j*` Japanese, `z*` Chinese.

**Harness shows "server exited" or protocol errors**
- Point the command at `.venv\Scripts\python.exe`, not the system Python.
- Do not wrap the server in a script that prints to stdout.
- Inspect the harness's MCP stderr log; model-loading status is logged there.

## Privacy and licenses

- Audio is captured, transcribed, synthesized, and played entirely locally.
- The server keeps audio in memory only; `test_audio.py --save-wav` is the only
  path that writes audio, and only when explicitly requested.
- Faster-Whisper / CTranslate2: MIT. Kokoro-82M model weights: Apache 2.0.
  `kokoro-onnx`: MIT. See the upstream projects for details.
