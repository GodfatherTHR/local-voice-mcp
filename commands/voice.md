Start a hands-free voice conversation with the local-voice MCP server.

Available tools:
- mcp__local-voice__listen(max_duration_seconds=20, silence_timeout=1.2)
- mcp__local-voice__speak(text, voice="amelia", speed=1.0)
- mcp__local-voice__list_voices()

Protocol:
1. Call mcp__local-voice__listen with max_duration_seconds=20 and silence_timeout=1.2.
2. If the transcript is "[No speech detected]", call listen once more; if it is still silent, stop and wait for the user.
3. Every turn must end with a spoken reply: answer in 2-3 short, natural sentences, even after long tool work, then call mcp__local-voice__speak with that exact answer, voice "amelia" (NeuTTS Mini 1), speed 1.0. Never skip speaking.
4. After speaking, call listen again for the next turn. Continue for up to 10 turns or until the user says stop, goodbye, "hej då", or "that's all".
5. Keep spoken replies short. Do not read Markdown, code blocks, URLs, or long lists aloud.
6. If the user speaks Swedish, answer in simple Swedish first when possible, then English if needed. The TTS voice is English, so keep it simple.
7. Use the tool results directly. Do not print or repeat raw tool payloads.
8. If a task produces a long result, speak only a short summary of its key points, never the whole output.
