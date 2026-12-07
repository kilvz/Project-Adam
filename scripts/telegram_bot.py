#!/usr/bin/env python3
"""Telegram <-> Adam bridge.

Long-polls the Telegram Bot API and forwards messages to the standalone Adam
API (`POST /chat`). Each Telegram account gets its own Adam profile, adapter
and latent partition.

Supported inputs: text, photos (largest size), image documents, voice notes and
audio files (converted to 16 kHz mono WAV with ffmpeg). Voice input gets a voice
reply when edge-tts is installed; `/voice on` makes every reply spoken.

Token: $TELEGRAM_BOT_TOKEN, or TELEGRAM_BOT_TOKEN=... in
$ADAM_TELEGRAM_ENV (default ~/.local/share/adam/telegram.env).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

API = "https://api.telegram.org"
ADAM_URL = os.environ.get("ADAM_URL", "http://127.0.0.1:8765").rstrip("/")
DEFAULT_ENV = Path(
    os.environ.get(
        "ADAM_TELEGRAM_ENV",
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "adam/telegram.env",
    )
)
VOICE_STATE = DEFAULT_ENV.parent / "telegram_voice.json"
TTS_VOICE = os.environ.get("ADAM_TTS_VOICE", "en-US-AriaNeural")
MAX_MESSAGE = 4000
MAX_TTS_CHARS = 600
POLL_TIMEOUT = 50
ALLOWED = {x.strip() for x in os.environ.get("ADAM_ALLOWED_USERS", "").split(",") if x.strip()}

_stop = False


def _sigterm(_signum, _frame):
    global _stop
    _stop = True


def load_token() -> str:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if token:
        return token
    if DEFAULT_ENV.exists():
        for line in DEFAULT_ENV.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("TELEGRAM_BOT_TOKEN="):
                return line.split("=", 1)[1].strip()
    sys.exit(f"TELEGRAM_BOT_TOKEN not set (env or {DEFAULT_ENV})")


def load_voice_state() -> dict:
    try:
        return json.loads(VOICE_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_voice_state(state: dict):
    try:
        VOICE_STATE.write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass


class Bot:
    def __init__(self, token: str):
        self.token = token
        self.base = f"{API}/bot{token}"
        self.session = requests.Session()
        me = self.session.get(f"{self.base}/getMe", timeout=20).json()
        if not me.get("ok"):
            sys.exit(f"invalid bot token: {me}")
        self.username = me["result"].get("username", "?")
        self.id = me["result"]["id"]
        self.voice_users = load_voice_state()
        self.tts_ok = self._check_tts()

    @staticmethod
    def _check_tts() -> bool:
        try:
            import edge_tts  # noqa: F401
            return shutil.which("ffmpeg") is not None
        except ImportError:
            return False

    # ── Telegram ────────────────────────────────────────────────────
    def call(self, method: str, **params):
        resp = self.session.post(f"{self.base}/{method}", data=params, timeout=70)
        try:
            return resp.json()
        except ValueError:
            return {"ok": False, "description": resp.text[:200]}

    def send(self, chat_id: int, text: str, reply_to: int | None = None):
        text = text or "(empty reply)"
        for start in range(0, len(text), MAX_MESSAGE):
            chunk = text[start:start + MAX_MESSAGE]
            params = {"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}
            if reply_to and start == 0:
                params["reply_to_message_id"] = reply_to
            self.call("sendMessage", **params)

    def send_voice(self, chat_id: int, path: Path, caption: str = ""):
        with path.open("rb") as fh:
            resp = self.session.post(
                f"{self.base}/sendAudio",
                data={"chat_id": chat_id, "caption": caption[:200], "title": "Adam"},
                files={"audio": ("adam.mp3", fh, "audio/mpeg")},
                timeout=120,
            )
        return resp.json().get("ok", False)

    def typing(self, chat_id: int):
        self.call("sendChatAction", chat_id=chat_id, action="typing")

    def download(self, file_id: str) -> bytes:
        info = self.call("getFile", file_id=file_id)
        if not info.get("ok"):
            raise RuntimeError(info.get("description", "getFile failed"))
        path = info["result"]["file_path"]
        resp = self.session.get(f"{API}/file/bot{self.token}/{path}", timeout=120)
        resp.raise_for_status()
        return resp.content

    # ── Media ───────────────────────────────────────────────────────
    @staticmethod
    def to_wav(data: bytes) -> bytes | None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.media"
            dst = Path(tmp) / "out.wav"
            src.write_bytes(data)
            subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
                check=True,
            )
            return dst.read_bytes()

    def speak(self, text: str) -> Path | None:
        if not self.tts_ok:
            return None
        clean = re.sub(r"[*_`#>\[\]()]", "", text)[:MAX_TTS_CHARS].strip()
        if not clean:
            return None
        import edge_tts

        out = Path(tempfile.mkdtemp(prefix="adam-tts-")) / "reply.mp3"

        async def _run():
            await asyncio.wait_for(
                edge_tts.Communicate(clean, TTS_VOICE).save(str(out)),
                timeout=20,
            )

        try:
            asyncio.run(_run())
            return out if out.exists() and out.stat().st_size > 0 else None
        except Exception:
            return None

    # ── Adam ────────────────────────────────────────────────────────
    def ask_adam(self, text: str, user_id: str, image: bytes | None = None,
                 audio: bytes | None = None) -> str:
        payload = {"message": text, "user_id": user_id}
        if image:
            payload["image_base64"] = base64.b64encode(image).decode()
        if audio:
            payload["audio_base64"] = base64.b64encode(audio).decode()
        resp = requests.post(f"{ADAM_URL}/chat", json=payload, timeout=300)
        resp.raise_for_status()
        return resp.json().get("reply", "")

    # ── Dispatch ────────────────────────────────────────────────────
    def handle(self, message: dict):
        chat_id = message["chat"]["id"]
        user = message.get("from", {})
        if user.get("is_bot"):
            return
        user_id = f"tg{user.get('id', chat_id)}"
        if ALLOWED and str(user.get("id", chat_id)) not in ALLOWED:
            return
        text = message.get("text") or message.get("caption") or ""

        if text.startswith("/start"):
            self.send(chat_id,
                      f"Adam is here (@{self.username}).\n"
                      "Send text, a photo, a voice note, or an audio file.\n"
                      "Each person gets a separate memory.\n"
                      "Commands: /id, /health, /voice on|off, /help")
            return
        if text.startswith("/help"):
            self.send(chat_id,
                      "Text, photos, voice notes and audio files are supported.\n"
                      "/voice on — speak every reply; /voice off — text only\n"
                      "/id — your Telegram id\n/health — backend status")
            return
        if text.startswith("/id"):
            self.send(chat_id, f"your id: {user_id}")
            return
        if text.startswith("/health"):
            try:
                h = requests.get(f"{ADAM_URL}/health", timeout=5).json()
                self.send(chat_id, f"adam: {h}")
            except Exception as exc:
                self.send(chat_id, f"adam is unreachable: {exc}")
            return
        if text.startswith("/voice"):
            arg = text.split(maxsplit=1)[1].strip().lower() if " " in text else ""
            if arg in ("on", "off"):
                self.voice_users[user_id] = arg == "on"
                save_voice_state(self.voice_users)
                self.send(chat_id, f"voice replies: {arg}")
            else:
                state = "on" if self.voice_users.get(user_id) else "off"
                self.send(chat_id, f"voice replies are {state}. Use /voice on or /voice off.")
            return

        image = audio = None
        voice_input = False
        if message.get("photo"):
            image = self.download(message["photo"][-1]["file_id"])
            text = text or "What is in this image?"
        elif message.get("document", {}).get("mime_type", "").startswith("image/"):
            image = self.download(message["document"]["file_id"])
            text = text or "What is in this image?"
        elif message.get("voice") or message.get("audio"):
            media = message.get("voice") or message.get("audio")
            raw = self.download(media["file_id"])
            audio = self.to_wav(raw)
            if audio is None:
                self.send(chat_id, "Voice needs ffmpeg on the server; send text for now.")
                return
            voice_input = True
            text = text or "I sent a voice message."

        if not text:
            return

        self.typing(chat_id)
        try:
            reply = self.ask_adam(text, user_id, image=image, audio=audio)
        except requests.HTTPError as exc:
            body = exc.response.text[:300] if exc.response is not None else str(exc)
            reply = f"Adam API error: {body}"
        except Exception as exc:
            reply = f"Adam is unreachable: {exc}"

        want_voice = voice_input or self.voice_users.get(user_id, False)
        sent_voice = False
        if want_voice:
            path = self.speak(reply)
            if path is not None:
                sent_voice = self.send_voice(chat_id, path)
                try:
                    path.unlink()
                    path.parent.rmdir()
                except OSError:
                    pass
        if not sent_voice:
            self.send(chat_id, reply, reply_to=message.get("message_id"))

    def run(self):
        print(f"@{self.username} connected -> {ADAM_URL} | tts={self.tts_ok}", flush=True)
        init = self.call("getUpdates", offset=-1, timeout=0)
        offset = 0
        if init.get("ok") and init.get("result"):
            offset = init["result"][-1]["update_id"] + 1

        while not _stop:
            try:
                data = self.call("getUpdates", offset=offset, timeout=POLL_TIMEOUT,
                                 allowed_updates=json.dumps(["message"]))
            except requests.RequestException as exc:
                print(f"poll error: {exc}", flush=True)
                time.sleep(3)
                continue
            if not data.get("ok"):
                print(f"telegram error: {data}", flush=True)
                time.sleep(5)
                continue
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                message = update.get("message")
                if not message:
                    continue
                try:
                    self.handle(message)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    try:
                        self.send(message["chat"]["id"], "Something went wrong handling that message.")
                    except Exception:
                        pass


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)
    Bot(load_token()).run()


if __name__ == "__main__":
    main()
