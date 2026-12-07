"""SSRF-safe, size- and time-bounded HTTP fetching."""
from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urlparse

import requests

USER_AGENT = "AdamResearch/1.0 (local agent; +https://github.com/kilvz/Project-Adam)"
BLOCKED_HOSTS = {"localhost", "metadata.google.internal"}


def _is_public(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in BLOCKED_HOSTS:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if (addr.is_private or addr.is_loopback or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            return False
    return True


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "nav", "footer"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "nav", "footer") and self._skip:
            self._skip -= 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch_text(url: str, timeout: float = 10.0, max_bytes: int = 2_000_000,
               session: requests.Session | None = None):
    if not _is_public(url):
        return None
    s = session or requests.Session()
    try:
        resp = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout,
                     stream=True, allow_redirects=True)
        if not _is_public(resp.url):
            return None
        ctype = resp.headers.get("content-type", "")
        if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
            return None
        chunks, size = [], 0
        for chunk in resp.iter_content(65536):
            chunks.append(chunk)
            size += len(chunk)
            if size >= max_bytes:
                break
        raw = b"".join(chunks)[:max_bytes]
        encoding = resp.encoding or "utf-8"
        body = raw.decode(encoding, errors="replace")
        return html_to_text(body) if "html" in ctype else body.strip()
    except Exception:
        return None
