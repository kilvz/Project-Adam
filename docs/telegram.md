# Telegram bridge

A standalone bot (`scripts/telegram_bot.py`) talks to the local Adam API. One
Telegram account = one Adam profile, adapter and latent partition.

```
Telegram  ->  bot (long polling)  ->  POST /chat {message, user_id}  ->  COGNET
```

## Start / stop

```bash
scripts/adam.sh bot-start     # also starts the API if needed
scripts/adam.sh bot-status
scripts/adam.sh bot-logs
scripts/adam.sh bot-stop
```

The token is read from `TELEGRAM_BOT_TOKEN` or
`~/.local/share/adam/telegram.env` (mode 600). Never commit it:

```bash
TELEGRAM_BOT_TOKEN=...   # rotate with @BotFather if it ever leaks
```

Optional allowlist: `ADAM_ALLOWED_USERS=12345,67890` (Telegram numeric ids).
Unset means anyone who finds the bot can talk to it.

## What it accepts

| Input | Path |
|---|---|
| Text | `POST /chat` |
| Photo / image document | downloaded → vision caption + `image_base64` → VisionEncoder |
| Voice note / audio file | ffmpeg → WAV → faster-whisper transcript + `audio_base64` → AudioEncoder |
| Voice reply | edge-tts (if installed) → `sendAudio`; `/voice on|off` per user |

Voice replies are on by default only for voice input; `/voice on` makes every
reply spoken, `/voice off` returns to text.

Understanding is two-layered:

- **Caption / transcript** is what Adam's language model reads. Images are
  captioned by `ADAM_VISION_MODEL` (default `qwen3.7-plus` on OpenCode Go);
  voice is transcribed locally by faster-whisper
  (`ADAM_WHISPER_MODEL`, default `base`).
- **Raw media** is still passed to Adam's VisionEncoder/AudioEncoder, so the
  latent memory sees the signal too.

If captioning or transcription fails, the bot falls back to "I sent a photo" /
"I sent a voice message" and still records the sensory latent.

## Multi-user behaviour

- `user_id = tg<telegram id>` is passed explicitly, so name detection never
  switches accounts.
- Switching users saves/loads the per-user LoRA adapter and clears working
  memory; semantic memory applies that user's latent partition.
- The API serialises `agent.chat` with a lock (`_CHAT_LOCK`): one process, one
  agent, no interleaved profiles. Expect queueing when several people chat at
  once; each reply still takes one generation.
- Profiles live under `~/.local/share/adam/memory/` (or `ADAM_RUNTIME`).

## Known limits

- The bot is long-polling, so only one instance may run per token (a second
  gets Telegram 409).
- Generation latency is the backend's latency (OpenCode Go, `deepseek-v4.1-flash`); the bot shows "typing" while waiting.
- Photos/audio need Pillow and ffmpeg on the host; voice replies need
  `edge-tts` in the venv.
- No moderation layer: add `ADAM_ALLOWED_USERS` before sharing the bot widely.
