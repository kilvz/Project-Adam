"""Claim/quote verification and the 2-domain rule."""
from __future__ import annotations

import re


def _norm(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extractive(quotes, limit=700):
    out = []
    for q in quotes[:3]:
        out.append(q["text"][:300].strip())
        if sum(len(x) for x in out) >= limit:
            break
    return " ".join(out)[:limit]


def verify_packet(query, parsed, quotes, cfg):
    policy = cfg["research"]["policy"]
    by_source = {}
    for q in quotes:
        by_source.setdefault(q["source_id"], []).append(_norm(q["text"]))

    claims_in = (parsed or {}).get("claims") or []
    claims, dropped = [], 0
    for claim in claims_in:
        text = str(claim.get("text", "")).strip()
        quote = str(claim.get("quote", "")).strip()
        ids = claim.get("source_ids") or []
        if not text or not quote or not ids:
            dropped += 1
            continue
        ok = False
        for sid in ids:
            haystack = " ".join(by_source.get(sid, []))
            if haystack and _norm(quote) in haystack:
                ok = True
                break
        if ok:
            claims.append({"text": text, "source_ids": ids, "quote": quote})
        else:
            dropped += 1

    used = {sid for c in claims for sid in c["source_ids"]}
    if not used:  # extractive fallback: keep provenance of what was read
        used = {q["source_id"] for q in quotes[:3]}
    sources = {}
    for q in quotes:
        if q["source_id"] in used and q["source_id"] not in sources:
            sources[q["source_id"]] = {
                "id": q["source_id"], "url": q["url"], "domain": q["domain"],
            }
    domains = {s["domain"] for s in sources.values() if s.get("domain")}

    min_domains = int(policy.get("verified_min_domains", 2))
    verified = bool(claims) and len(domains) >= min_domains
    flags = []
    if not claims:
        flags.append("no_supported_claims")
    if dropped:
        flags.append("dropped_claims")
    if claims and len(domains) == 1:
        flags.append("single_source")
    if not verified:
        flags.append("unverified")

    summary = str((parsed or {}).get("summary", "")).strip()
    if not summary:
        summary = _extractive(quotes)
        flags.append("extractive_summary")

    return {
        "summary": summary[: policy.get("max_summary_chars", 1200)],
        "claims": claims,
        "sources": list(sources.values()),
        "flags": sorted(set(flags)),
        "verified": verified,
        "confidence": 0.8 if verified else 0.4,
        "query": query,
    }
