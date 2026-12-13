"""Official Claude API prices (USD per million tokens), and the cost of one
request from its usage. From platform.claude.com/docs/en/about-claude/pricing
(checked 2026-10-12); update PRICES when it changes.

Claude Haiku 5.5 is priced by each request's prompt length: a request whose
prompt -- input + cache reads + cache writes -- is over 100,000 tokens pays the
higher prices for all of its tokens, output included. Every other model has one
price at any length. Cache reads are 0.1x the input price except where listed.

Why this exists: Claude Code's own `total_cost_usd` prices models it does not
know with a default (its modelUsage says costBasis "unknown"); for Haiku 5.5
that came out about ten times too high.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

# where each table comes from, and when it was last checked against it
SOURCES = {"anthropic": ("https://platform.claude.com/docs/en/about-claude/pricing", "2026-10-25"),
           "openai": ("https://developers.openai.com/api/docs/pricing", "2026-10-25"),
           "google": ("https://ai.google.dev/gemini-api/docs/pricing", "2026-10-29")}

#            input   5m write  1h write  cache read  output
_ROW = ("input", "write_5m", "write_1h", "cache_read", "output")
PRICES = {
    "claude-fable-5-1": (10.0, 12.50, 20.0, 0.25, 50.0),
    "claude-mythos-5-1": (10.0, 12.50, 20.0, 0.25, 50.0),
    "claude-fable-5": (10.0, 12.50, 20.0, 1.00, 50.0),
    "claude-mythos-5": (10.0, 12.50, 20.0, 1.00, 50.0),
    "claude-opus-5-5": (4.0, 5.0, 8.0, 0.20, 20.0),
    "claude-opus-5": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-8": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-7": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-6": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-opus-4-5": (5.0, 6.25, 10.0, 0.50, 25.0),
    "claude-sonnet-5-5": (2.0, 2.50, 4.0, 0.10, 10.0),
    "claude-sonnet-5": (2.0, 2.50, 4.0, 0.20, 10.0),
    "claude-sonnet-4-6": (3.0, 3.75, 6.0, 0.30, 15.0),
    "claude-sonnet-4-5": (3.0, 3.75, 6.0, 0.30, 15.0),
    "claude-haiku-4-5": (1.0, 1.25, 2.0, 0.10, 5.0),
}
# prompt-length tiers: (threshold, prices at or under it, prices over it)
TIERED = {
    "claude-haiku-5-5": (100_000, (0.10, 0.125, 0.20, 0.01, 0.50),
                         (0.50, 0.625, 1.00, 0.05, 2.50)),
}


# OpenAI (Codex CLI), per request by its input size: (threshold, prices at or
# under it, prices over it), each (input, 30m cache write, 12h cache write,
# cached input, output); reasoning tokens are part of output
OPENAI_TIERED = {
    "gpt-6.1-sol": (272_000, (2.00, 2.50, 5.00, 0.10, 10.00), (4.00, 5.00, 10.00, 0.20, 15.00)),
    "gpt-6-luna": (272_000, (0.10, 0.125, 0.25, 0.01, 0.50), (0.20, 0.25, 0.50, 0.02, 0.75)),
    # GPT-6.1 Terra: from the pricing page as the user sent it, 2026-10-27
    "gpt-6.1-terra": (272_000, (1.00, 1.25, 2.50, 0.05, 5.00), (2.00, 2.50, 5.00, 0.10, 7.50)),
}
OPENAI_ROW = ("input", "write_30m", "write_12h", "cached_input", "output")


def openai_request_cost(model: str, u: dict) -> float | None:
    """USD for one Responses-API request from Codex's token usage
    (input_tokens incl. cached and cache-written ones, cached_input_tokens,
    cache_write_input_tokens, output_tokens incl. reasoning). Cache writes are
    priced at the 30-minute rate, Codex's default retention."""
    m = (model or "").lower()
    if m not in OPENAI_TIERED:
        return None
    limit, low, high = OPENAI_TIERED[m]
    inp = u.get("input_tokens") or 0
    cached = u.get("cached_input_tokens") or 0
    write = u.get("cache_write_input_tokens") or 0
    out = u.get("output_tokens") or 0
    pi, pw30, _pw12, pr, po = high if inp > limit else low
    return (max(0, inp - cached - write) * pi + write * pw30 + cached * pr + out * po) / 1e6


def openai_basis(models) -> dict:
    rows = {}
    for m in sorted(set(models)):
        t = OPENAI_TIERED.get((m or "").lower())
        rows[m] = None if t is None else {"threshold_input_tokens": t[0],
                                          "at_or_under": dict(zip(OPENAI_ROW, t[1])),
                                          "over": dict(zip(OPENAI_ROW, t[2])),
                                          "cache_writes_priced_at": "write_30m"}
    url, checked = SOURCES["openai"]
    return {"usd_per_million_tokens": rows, "source": url, "checked": checked}


# Google (Gemini CLI): (input, cached input, output incl. thinking), per million
# tokens, paid tier; implicit caching only (no cache-write or storage charge).
# gemini-4-argon: the prices until 2026-11-30 (they double from 2026-12-01);
# gemini-3.8-flash: until 2026-12-31 (they double from 2027-01-01)
GOOGLE = {
    "gemini-4-argon": (2.00, 0.10, 10.00),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
}
GOOGLE_ROW = ("input", "cached_input", "output")


def gemini_request_cost(model: str, u: dict) -> float | None:
    """USD for one Gemini request from the Gemini CLI's token record (input
    incl. cached, cached, output, thoughts: thinking is billed as output)."""
    p = GOOGLE.get((model or "").lower())
    if p is None:
        return None
    inp, cached = u.get("input") or 0, u.get("cached") or 0
    out = (u.get("output") or 0) + (u.get("thoughts") or 0)
    return (max(0, inp - cached) * p[0] + cached * p[1] + out * p[2]) / 1e6


def gemini_basis(models) -> dict:
    rows = {m: (None if (m or "").lower() not in GOOGLE else dict(zip(GOOGLE_ROW, GOOGLE[m.lower()])))
            for m in sorted(set(models))}
    url, checked = SOURCES["google"]
    return {"usd_per_million_tokens": rows, "source": url, "checked": checked}


def gemini_requests(gemini_home: str | Path, since: float = 0.0) -> list[tuple[str, dict]]:
    """(model, tokens) of every model response in the Gemini CLI's session
    files (tmp/<project>/chats/session-*.jsonl written after `since`). The CLI
    writes a response again when it adds its tool calls: one per message id."""
    keys = ("input", "output", "cached", "thoughts", "tool", "total")
    out = []
    for f in sorted(glob.glob(str(Path(gemini_home) / "tmp" / "*" / "chats" / "session-*.jsonl"))):
        if os.path.getmtime(f) < since:
            continue
        msgs = {}
        with open(f, errors="replace") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("type") == "gemini" and isinstance(e.get("tokens"), dict):
                    msgs[e.get("id")] = (e.get("model") or "", {k: e["tokens"].get(k) or 0 for k in keys})
        out += list(msgs.values())
    return out


def codex_requests(codex_home: str | Path, since: float = 0.0) -> list[tuple[str, dict]]:
    """(model, usage) of every model request in the Codex sessions under
    codex_home (sessions/**/rollout-*.jsonl written after `since`): each
    response's token_usage_record (one per response id); a session without
    them falls back to the increments of its cumulative token_count, so a
    repeated event (a rate-limit refresh) counts nothing."""
    keys = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
            "output_tokens", "reasoning_output_tokens", "total_tokens")
    out = []
    for f in sorted(glob.glob(str(Path(codex_home) / "sessions" / "**" / "rollout-*.jsonl"), recursive=True)):
        if os.path.getmtime(f) < since:
            continue
        model, prev, records, counts, seen = "", None, [], [], set()
        with open(f, errors="replace") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = e.get("payload") if isinstance(e.get("payload"), dict) else {}
                if e.get("type") == "turn_context" and p.get("model"):
                    model = p["model"]
                elif e.get("type") == "token_usage_record" and isinstance(p.get("usage"), dict):
                    rid = p.get("response_id")
                    if rid not in seen:
                        seen.add(rid)
                        records.append((model, {k: p["usage"].get(k) or 0 for k in keys}))
                elif p.get("type") == "token_count" and isinstance(p.get("info"), dict):
                    tot = p["info"].get("total_token_usage") or {}
                    if prev is not None and all((tot.get(k) or 0) == (prev.get(k) or 0) for k in keys):
                        continue
                    counts.append((model, {k: (tot.get(k) or 0) - ((prev or {}).get(k) or 0) for k in keys}))
                    prev = tot
        out += records or counts
    return out


def _base(model: str) -> str:
    """'claude-haiku-4-5-20251001' -> 'claude-haiku-4-5'."""
    m = (model or "").lower()
    for k in sorted(list(PRICES) + list(TIERED), key=len, reverse=True):
        if m == k or m.startswith(k + "-") or m.startswith(k + "["):
            return k
    return m


def known(model: str) -> bool:
    b = _base(model)
    return b in PRICES or b in TIERED


def request_cost(model: str, usage: dict) -> float | None:
    """USD for one request (Anthropic usage dict), or None for an unknown model."""
    b = _base(model)
    inp = usage.get("input_tokens") or 0
    read = usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or 0
    cc = usage.get("cache_creation") or {}
    w1 = cc.get("ephemeral_1h_input_tokens") or 0
    w5 = cc.get("ephemeral_5m_input_tokens")
    w5 = write - w1 if w5 is None else w5
    out = usage.get("output_tokens") or 0
    if b in TIERED:
        limit, low, high = TIERED[b]
        p = high if inp + read + write > limit else low
    elif b in PRICES:
        p = PRICES[b]
    else:
        return None
    pi, pw5, pw1, pr, po = p
    return (inp * pi + w5 * pw5 + w1 * pw1 + read * pr + out * po) / 1e6


def basis(models) -> dict:
    """The price rows a cost was computed with, and their source: for the
    run record."""
    rows = {}
    for m in sorted(set(models)):
        b = _base(m)
        if b in TIERED:
            lim, lo, hi = TIERED[b]
            rows[m] = {"threshold_prompt_tokens": lim, "at_or_under": dict(zip(_ROW, lo)),
                       "over": dict(zip(_ROW, hi))}
        elif b in PRICES:
            rows[m] = dict(zip(_ROW, PRICES[b]))
        else:
            rows[m] = None
    url, checked = SOURCES["anthropic"]
    return {"usd_per_million_tokens": rows, "source": url, "checked": checked}


def transcript_requests(workdir: str | Path, since: float = 0.0,
                        root: str | Path | None = None) -> list[tuple[str, dict]]:
    """(model, final usage) of every request in the Claude Code session
    transcripts of a working directory (<root>/<dir>/*.jsonl, root by default
    ~/.claude/projects; workdir as Claude Code saw it -- /workspace in the
    docker sandbox), written after `since` (epoch s). A request's content
    blocks are logged as separate entries; the one with the most output tokens
    holds its final usage."""
    wd = str(workdir) if root is not None else str(Path(workdir).resolve())
    key = wd.replace("/", "-").replace(".", "-").replace("_", "-")
    root = Path(root) if root is not None else Path(os.path.expanduser("~/.claude/projects"))
    files = [f for f in glob.glob(str(root / key / "*.jsonl")) if os.path.getmtime(f) >= since]
    reqs = {}
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                m = e.get("message")
                if e.get("type") != "assistant" or not isinstance(m, dict) or not m.get("usage"):
                    continue
                mid = m.get("id") or e.get("uuid")
                u = m["usage"]
                old = reqs.get(mid)
                if old is None or (u.get("output_tokens") or 0) > (old[1].get("output_tokens") or 0):
                    reqs[mid] = (m.get("model") or "", u)
    return list(reqs.values())


def cost_of(requests) -> dict:
    """Total cost of [(model, usage)], with how many requests were over a
    long-prompt threshold and which models had no price."""
    total, over, unknown = 0.0, 0, set()
    for model, u in requests:
        c = request_cost(model, u)
        if c is None:
            unknown.add(model)
            continue
        total += c
        b = _base(model)
        if b in TIERED:
            limit = TIERED[b][0]
            if (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) \
                    + (u.get("cache_creation_input_tokens") or 0) > limit:
                over += 1
    return {"cost_usd": round(total, 4), "requests": len(requests),
            "requests_over_long_prompt_threshold": over, "unpriced_models": sorted(unknown)}
