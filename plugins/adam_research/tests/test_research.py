"""Tests for the detached research plugin (no network)."""
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))

from adam_research.curiosity import CuriosityQueue  # noqa: E402
from adam_research.research.agent import _extract_json  # noqa: E402
from adam_research.research.extract import extract_quotes  # noqa: E402
from adam_research.research.fetch import _is_public  # noqa: E402
from adam_research.research.verify import verify_packet  # noqa: E402


CFG = {
    "research": {
        "policy": {
            "verified_min_domains": 2,
            "max_summary_chars": 1200,
        }
    }
}


def _quote(sid, domain, text):
    return {"source_id": sid, "domain": domain, "url": f"https://{domain}/x",
            "text": text}


def test_ssrf_blocks_private_and_loopback():
    assert not _is_public("http://127.0.0.1/")
    assert not _is_public("http://localhost/")
    assert not _is_public("http://10.0.0.5/")
    assert not _is_public("file:///etc/passwd")


def test_extract_quotes_dedupes_and_limits():
    docs = [
        {"url": "https://a.example/1", "domain": "a.example",
         "text": "A" * 100 + "\n\n" + "A" * 100},
        {"url": "https://b.example/2", "domain": "b.example",
         "text": "B" * 120},
    ]
    quotes = extract_quotes(docs, max_quotes=5, max_per_doc=2)
    assert 1 <= len(quotes) <= 5
    assert len({q["text"] for q in quotes}) == len(quotes)
    assert quotes[0]["source_id"] == "s1"


def test_verify_requires_two_domains():
    quotes = [
        _quote("s1", "a.example", "The sky is blue because of Rayleigh scattering."),
        _quote("s2", "b.example", "Rayleigh scattering makes the sky appear blue."),
    ]
    parsed = {"summary": "Scattering makes the sky blue.",
              "claims": [
                  {"text": "sky is blue", "source_ids": ["s1"],
                   "quote": "The sky is blue because of Rayleigh scattering."},
                  {"text": "Rayleigh scattering", "source_ids": ["s2"],
                   "quote": "Rayleigh scattering makes the sky appear blue."},
              ]}
    packet = verify_packet("why is the sky blue", parsed, quotes, CFG)
    assert packet["verified"] is True
    assert "single_source" not in packet["flags"]

    one = verify_packet("q", parsed, quotes[:1], CFG)
    assert one["verified"] is False
    assert "single_source" in one["flags"]


def test_verify_drops_unsupported_claim():
    quotes = [_quote("s1", "a.example", "The sky is blue."),
              _quote("s2", "b.example", "Water is wet.")]
    parsed = {"summary": "claim", "claims": [
        {"text": "sky is green", "source_ids": ["s1"], "quote": "sky is green"},
        {"text": "water is wet", "source_ids": ["s2"], "quote": "Water is wet."},
    ]}
    packet = verify_packet("q", parsed, quotes, CFG)
    assert [c["text"] for c in packet["claims"]] == ["water is wet"]
    assert "dropped_claims" in packet["flags"]


def test_agent_json_parsing():
    raw = 'Here you go:\n```json\n{"summary": "x", "claims": []}\n```'
    assert _extract_json(raw) == {"summary": "x", "claims": []}
    assert _extract_json("no json here") is None


def test_curiosity_queue_bounds_and_dedupes(tmp_path):
    q = CuriosityQueue(str(tmp_path / "q.json"), max_items=2)
    assert q.add("alpha")
    assert not q.add("Alpha")
    assert q.add("beta")
    assert q.add("gamma")
    assert len(q.items) == 2
    assert q.pop()["topic"]
