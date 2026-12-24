Start a hands-free Bangla voice conversation with the local-voice MCP server.

Available tools:
- mcp__local-voice__listen_bangla(max_duration_seconds=20, silence_timeout=1.2)
- mcp__local-voice__listen(max_duration_seconds=20, silence_timeout=1.2, language="bn")
- mcp__local-voice__speak(text, speed=1.0)
- mcp__local-voice__converse(prompt_to_speak, max_listen_seconds=20, language="bn")
- mcp__local-voice__list_voices()

Language routing (automatic in the server):
- Bangla STT: listen_bangla uses the Bangla Whisper model (OmiKhan/bangla-asr-whisper-medium-live-ct2, language="bn"). English listen auto-detects and is untouched.
- Bangla TTS: speak detects Bangla script ([\u0980-\u09FF]) and speaks with Piper bn_BD-google-medium (speaker_id=0); the voice argument is ignored for Bangla. English text goes to NeuTTS as before.

Protocol:
1. Call mcp__local-voice__listen_bangla with max_duration_seconds=20 and silence_timeout=1.2.
2. If the transcript is "[No speech detected]", call listen_bangla once more; if it is still silent, stop and wait for the user.
3. Every turn must end with a spoken reply: answer in Bangladeshi Bangla script (বাংলা লিপি) — never Banglish or Roman Bangla — in 2-3 short, natural sentences, even after long tool work, then call mcp__local-voice__speak with that exact Bangla text, speed 1.0. Never skip speaking.
4. After speaking, call listen_bangla again for the next turn. Continue for up to 10 turns or until the user says stop, বিদায়, আল্লাহ হাফেজ, goodbye, or "that's all".
5. Keep spoken replies short. Do not read Markdown, code blocks, URLs, or long lists aloud.
6. If the user speaks English, answer in English; the server routes English text to NeuTTS and Bangla text to Piper automatically.
7. Use the tool results directly. Do not print or repeat raw tool payloads.
8. If a task produces a long result, speak only a short Bangla summary of its key points, never the whole output.
