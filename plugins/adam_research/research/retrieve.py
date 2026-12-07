"""Retrieval: Wikipedia + DuckDuckGo HTML (+ optional SearXNG)."""
from __future__ import annotations

import base64
import html as html_lib
import re
from urllib.parse import parse_qs, unquote, urlparse

import requests

from .fetch import USER_AGENT, fetch_text

_WIKI_API = "https://en.wikipedia.org/w/api.php"
_TRUSTED = {
    "wikipedia.org", "britannica.com", "reuters.com", "bbc.com", "bbc.co.uk",
    "npr.org", "nytimes.com", "theguardian.com", "apnews.com", "nature.com",
    "science.org", "who.int", "un.org", "gov.uk", "europa.eu", "nasa.gov",
}
_BLOCKED = {
    "capital.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "youtube.com", "tiktok.com", "pinterest.com", "linkedin.com",
}
_STOP = {"what", "who", "where", "when", "why", "how", "the", "and", "for",
         "with", "about", "tell", "explain", "describe", "does", "did"}


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def wikipedia(query: str, limit: int = 2, timeout: float = 8.0):
    s = _session()
    out = []
    try:
        r = s.get(_WIKI_API, params={
            "action": "query", "list": "search", "srsearch": query,
            "format": "json", "srlimit": limit,
        }, timeout=timeout)
        pages = r.json().get("query", {}).get("search", [])
        if not pages:
            return out
        ids = "|".join(str(p["pageid"]) for p in pages)
        r = s.get(_WIKI_API, params={
            "action": "query", "prop": "extracts", "explaintext": 1,
            "exsectionformat": "plain", "pageids": ids, "format": "json",
        }, timeout=timeout)
        for page in r.json().get("query", {}).get("pages", {}).values():
            text = page.get("extract") or ""
            if text:
                out.append({
                    "url": f"https://en.wikipedia.org/?curid={page['pageid']}",
                    "title": page.get("title", ""),
                    "text": text,
                    "provider": "wikipedia",
                    "pageid": page["pageid"],
                })
    except Exception:
        pass
    return out


def wiki_extlinks(pageid: int, timeout: float = 8.0, limit: int = 3):
    """External links from a Wikipedia page, reference domains first."""
    try:
        r = _session().get(_WIKI_API, params={
            "action": "query", "prop": "extlinks", "pageids": pageid,
            "ellimit": "100", "format": "json",
        }, timeout=timeout)
        raw = r.json().get("query", {}).get("pages", {}).get(str(pageid), {})
        urls = [x.get("*", "") for x in raw.get("extlinks", [])]
    except Exception:
        return []
    scored = []
    for url in urls:
        if not url.startswith("http"):
            continue
        host = (urlparse(url).hostname or "").lower()
        reg = registrable_domain(host)
        if reg in ("wikipedia.org", "wikimedia.org") or reg in _BLOCKED:
            continue
        score = 3 if reg in _TRUSTED else 1
        if host.endswith((".gov", ".edu")):
            score += 2
        scored.append((score, url))
    scored.sort(reverse=True)
    out = []
    for _, url in scored[:limit]:
        out.append({"url": url, "title": "", "text": "", "provider": "wikipedia-link"})
    return out


def clean_query(query: str) -> str:
    q = re.sub(r"^(what|who|where|when|why|how)\s+(is|are|was|were|does|do|did|can|could|should)\s+", "", query.strip(), flags=re.I)
    q = re.sub(r"^(tell me about|explain|describe)\s+", "", q, flags=re.I)
    q = re.sub(r"^(the|a|an)\s+", "", q, flags=re.I)
    return q.rstrip("? ").strip()


def _decode_bing(href: str) -> str:
    href = html_lib.unescape(href)
    if "bing.com/ck/a" not in href:
        return href
    m = re.search(r"[?&]u=a1([^&]+)", href)
    if not m:
        return ""
    raw = m.group(1)
    raw += "=" * (-len(raw) % 4)
    try:
        return base64.urlsafe_b64decode(raw).decode("utf-8", errors="replace")
    except Exception:
        return ""


def bing(query: str, limit: int = 3, timeout: float = 8.0):
    out = []
    try:
        r = _session().get("https://www.bing.com/search", params={"q": query},
                           timeout=timeout)
        html = r.text
        for block in re.finditer(r'<li class="b_algo".*?</li>', html, re.S):
            chunk = block.group(0)
            m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', chunk, re.S)
            if not m:
                continue
            href = _decode_bing(m.group(1))
            title = re.sub("<[^>]+>", "", html_lib.unescape(m.group(2))).strip()
            snippet = ""
            sp = re.search(r"<p[^>]*>(.*?)</p>", chunk, re.S)
            if sp:
                snippet = re.sub(r"\s+", " ",
                                 re.sub("<[^>]+>", "", html_lib.unescape(sp.group(1)))).strip()
            if href.startswith("http") and "bing.com" not in href:
                out.append({"url": href, "title": title, "text": snippet,
                            "provider": "bing"})
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out


def duckduckgo(query: str, limit: int = 3, timeout: float = 8.0):
    s = _session()
    out = []
    try:
        r = s.post("https://html.duckduckgo.com/html/", data={"q": query}, timeout=timeout)
        html = r.text
        for match in re.finditer(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            html, re.S,
        ):
            href, title = match.group(1), re.sub("<[^>]+>", "", match.group(2))
            if "uddg=" in href:
                qs = parse_qs(urlparse(href).query)
                href = unquote(qs.get("uddg", [href])[0])
            if not href.startswith("http"):
                continue
            out.append({"url": href, "title": title.strip(), "text": "",
                        "provider": "ddg"})
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out


def searxng(base_url: str, query: str, limit: int = 3, timeout: float = 8.0):
    if not base_url:
        return []
    try:
        r = _session().get(f"{base_url.rstrip('/')}/search",
                           params={"q": query, "format": "json"}, timeout=timeout)
        data = r.json()
        return [{"url": x["url"], "title": x.get("title", ""), "text": "",
                 "provider": "searxng"} for x in data.get("results", [])[:limit]
                if x.get("url")]
    except Exception:
        return []


def retrieve(query: str, cfg, max_pages: int = 3):
    """Return candidate sources, each with optional pre-fetched text."""
    rcfg = cfg["research"]["retrieval"]
    timeout = rcfg.get("timeout", 8)
    docs = []

    if rcfg.get("searxng_url"):
        docs += searxng(rcfg["searxng_url"], query, timeout=timeout)
    search_query = clean_query(query) or query
    if rcfg.get("wikipedia", True):
        docs += wikipedia(search_query, timeout=timeout)
    if rcfg.get("bing", True) and len(docs) < max_pages:
        docs += bing(search_query, limit=max_pages, timeout=timeout)
    if rcfg.get("ddg", False) and len(docs) < max_pages:
        docs += duckduckgo(search_query, limit=max_pages, timeout=timeout)

    # second domain from the Wikipedia page's own external links
    link_docs = []
    for doc in docs:
        if doc.get("provider") == "wikipedia" and doc.get("pageid"):
            link_docs += wiki_extlinks(doc["pageid"], timeout=timeout)
    docs += link_docs

    # fetch pages that came without text
    session = _session()
    for doc in docs:
        if len(docs) >= max_pages and doc.get("text"):
            continue
        if not doc.get("text"):
            text = fetch_text(doc["url"], timeout=timeout,
                              max_bytes=cfg["research"]["policy"]["max_page_bytes"],
                              session=session)
            if text:
                doc["text"] = text

    # score by title relevance + trusted domain, one page per registrable domain
    terms = [w for w in re.findall(r"[a-z0-9]+", query.lower())
             if len(w) > 3 and w not in _STOP]
    for doc in docs:
        host = urlparse(doc["url"]).hostname or ""
        doc["domain"] = host[4:] if host.startswith("www.") else host
        reg = registrable_domain(doc["domain"])
        title = (doc.get("title") or "").lower()
        score = sum(1 for t in terms if t in title)
        if reg in _TRUSTED:
            score += 3
        if reg in _BLOCKED:
            score -= 10
        doc["_score"] = score
    docs = [d for d in docs if d.get("text") and d["_score"] > 0]
    docs.sort(key=lambda d: d["_score"], reverse=True)

    seen_url, seen_domain, out = set(), set(), []
    for doc in docs:
        if doc["url"] in seen_url:
            continue
        reg = registrable_domain(doc["domain"])
        if reg in seen_domain:
            continue
        seen_url.add(doc["url"])
        seen_domain.add(reg)
        out.append(doc)
        if len(out) >= max_pages:
            break
    return out


def registrable_domain(host: str) -> str:
    parts = (host or "").lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host
