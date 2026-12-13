"""The coding agents: Claude Code and Codex CLI, behind one leg loop.

A run is a sequence of legs (sessions of the agent CLI), as in EmbodiedSWE's
agent-entry.sh. Leg 1 gets KICKOFF. Whenever the agent stops, the harness runs
the evaluation check (check(): program.py once on a held-out layout) and

    PASS          the run ends ("solved")
    NO PASS       the same conversation is resumed with CHECK_FAILED + NUDGE
    unavailable   resumed with NUDGE (a task without a check runs to budget)

until the time budget is spent ("timeout"). Nothing else ends a run -- not a
DONE, not an empty leg: an agent that returns at once is simply resumed. Only
a CLI that fails to start (20 legs in a row failing within 10 s) ends it
("cli_failed").

Where the CLI runs is the launcher's business: LocalLauncher (this machine, in
the workspace; --sandbox none) or sandbox.AgentLauncher (the agent's
container).

    ClaudeCodeAgent   claude -p ... (--continue for later legs), on the key in
                      api_key_env; tokens and cost per request from its
                      session transcripts
    CodexAgent        codex exec --json ... (exec resume <thread> later), in
                      the docker sandbox only, logged in with the key in
                      api_key_env into the run's own CODEX_HOME
    GeminiAgent       gemini -p ... -o stream-json (--resume <session> later),
                      in the docker sandbox only, on the key in api_key_env
                      (GEMINI_API_KEY in the container), its settings and
                      session files in the run's own gemini_home
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from harness.scoring import pricing

KICKOFF = ("You are a robotics programmer. Read TASK.md in this directory and complete it: write "
           "program.py, test it with ./dev_run, inspect the snapshots, and iterate until the program "
           "does the whole task. Keep the best version you have in program.py and run ./submit "
           "whenever it improves. Work only inside this directory.")
# --sandbox none: the agent's shell is limited to the workspace's scripts
LOCAL_SHELL = (" Run ./dev_run and ./submit as commands on their own -- no ;, &&, | or other "
               "commands around them: in this shell anything else is denied.")
NUDGE = ("You stopped, but this session is still running and the task is not finished. Nothing has "
         "been lost -- your workspace, your files and the simulator are as you left them. Pick up "
         "where you were: check the current state of your work, then carry on. Keep the best version "
         "you have in program.py and run ./submit whenever it improves. Keep working without stopping "
         "until the task is solved.")
CHECK_FAILED = ("The evaluation check just ran your program.py once on a layout you do not see, and it "
                "did not pass.")
FASTFAIL_S, FASTFAIL_N = 10.0, 20


def check_verdict(line: str | None) -> str:
    """'pass' / 'fail' / 'unavailable' from a check's line."""
    if not line or "unavailable" in line:
        return "unavailable"
    return "fail" if "NO PASS" in line else "pass" if "PASS" in line else "unavailable"


def key_id(key):
    """A key's fingerprint: the first 8 hex digits of its SHA-256. Says which
    key paid for a run; reveals nothing of the key."""
    return hashlib.sha256(key.encode()).hexdigest()[:8] if key else None


def find_claude():
    return (os.environ.get("CLAUDE_BIN") or shutil.which("claude")
            or os.environ.get("CLAUDE_CODE_EXECPATH"))


class LocalLauncher:
    """The agent CLI on this machine, in the workspace."""

    def __init__(self, ws: Path):
        self.workdir = str(ws)
        self.claude_bin = find_claude()

    def argv(self, cmd: list[str]) -> list[str]:
        return cmd

    def popen_kwargs(self) -> dict:
        # a nested session must not think it is the parent's child process;
        # its own process group: a kill also takes the agent's ./dev_run children
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        return dict(cwd=self.workdir, env=env, start_new_session=True)

    def kill(self):
        pass


def _kill(p, launcher):
    """Stop the CLI and what it started: its process group when it leads one
    (LocalLauncher), else the process; the launcher stops its container."""
    launcher.kill()
    try:
        if os.getpgid(p.pid) == p.pid:
            os.killpg(p.pid, 9)
            return
    except (ProcessLookupError, PermissionError):
        return
    p.kill()


class Agent:
    """The leg loop. A subclass provides _leg (one CLI session) and _usage."""
    name = ""

    def kickoff(self) -> str:
        return KICKOFF

    def run(self, ws: Path, log_path: Path, timeout: float, launcher=None, check=None) -> dict:
        """check(): the evaluation check's line (sandbox.check / run.local_check),
        or None. Returns the run's stats, also written to <run>/usage.json."""
        launcher = launcher or LocalLauncher(ws)
        self._prepare(launcher)
        t0 = time.time()
        legs, checks, end, fastfail = [], [], None, 0
        payload, resume = self.kickoff(), False
        with open(log_path, "w") as log:
            while True:
                if timeout - (time.time() - t0) <= 60:
                    end = "timeout"
                    break
                if resume:
                    print(f"[agent] -- leg {len(legs) + 1} (resumed), "
                          f"{(timeout - (time.time() - t0)) / 60:.0f} min left", flush=True)
                    log.write(json.dumps({"type": "harness", "leg": len(legs) + 1, "prompt": payload}) + "\n")
                ts = time.time()
                leg = self._leg(payload, resume, launcher, log, deadline=t0 + timeout)
                leg.update(leg=len(legs) + 1, t_end=round(time.time() - t0, 1),
                           seconds=round(time.time() - ts, 1))
                legs.append(leg)
                if leg["timed_out"]:
                    end = "timeout"
                    break
                if leg["exit_code"] not in (0, None) and leg["seconds"] < FASTFAIL_S:
                    fastfail += 1                # the CLI is not starting: not the agent's doing
                    if fastfail >= FASTFAIL_N:
                        end = "cli_failed"
                        break
                    time.sleep(15)
                else:
                    fastfail = 0
                line = check() if check is not None else None
                verdict = check_verdict(line)
                checks.append(dict(leg=leg["leg"], t=round(time.time() - t0, 1), verdict=verdict))
                print(f"[agent] -- check after leg {leg['leg']}: {line}", flush=True)
                log.write(json.dumps({"type": "harness_check", "leg": leg["leg"], "line": line}) + "\n")
                if verdict == "pass":
                    end = "solved"
                    break
                payload = (CHECK_FAILED + "\n\n" if verdict == "fail" else "") + NUDGE
                resume = True
        wall = time.time() - t0
        stats = {"agent": self.name, "model": self.model, "legs": len(legs), "end": end,
                 "wall_time": round(wall, 1), "checks": checks,
                 "first_pass_s": next((c["t"] for c in checks if c["verdict"] == "pass"), None),
                 "auth": f"api key from {self.api_key_env}" if self.api_key_env else "inherited",
                 "key_id": key_id(os.environ.get(self.api_key_env)) if self.api_key_env else None,
                 "result": legs[-1].get("result") if legs else None,
                 "usage": self._usage(legs, launcher, t0, wall, log_path)}
        log_path.with_name("usage.json").write_text(json.dumps(stats, indent=2))
        return stats

    def _prepare(self, launcher):
        pass

    def _stream(self, cmd, launcher, log, deadline, on_event):
        """Run one CLI session, feeding each JSON line to on_event; the budget
        is enforced even while the agent waits on a long tool call."""
        p = subprocess.Popen(launcher.argv(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, **launcher.popen_kwargs())
        expired = threading.Event()

        def _expire():
            expired.set()
            _kill(p, launcher)
        watchdog = threading.Timer(max(0.0, deadline - time.time()), _expire)
        watchdog.daemon = True
        watchdog.start()
        try:
            for line in p.stdout:
                log.write(line)
                log.flush()
                try:
                    on_event(json.loads(line))
                except json.JSONDecodeError:
                    continue
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _kill(p, launcher)
        finally:
            watchdog.cancel()
        return p.returncode, expired.is_set()


class ClaudeCodeAgent(Agent):
    name = "claude-code"
    TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
    DENIED = "WebFetch,WebSearch,Task,Agent"
    # the desktop app's / parent session's login: never handed to the agent
    SESSION_ENV_PREFIXES = ("CLAUDE_CODE_", "CLAUDE_AGENT_SDK", "CLAUDECODE")
    SESSION_ENV = ("ANTHROPIC_AUTH_TOKEN", "USE_LOCAL_OAUTH", "USE_STAGING_OAUTH")

    def __init__(self, model=None, max_turns=400, binary=None, api_key_env=None, base_url=None,
                 full_shell=False):
        """full_shell (the docker sandbox: the container confines it): any shell
        command; otherwise Bash is ./dev_run and ./submit only. max_turns: per leg."""
        self.model, self.max_turns, self.binary = model, max_turns, binary
        self.api_key_env, self.base_url, self.full_shell = api_key_env, base_url, full_shell
        self.allowed = ("Read,Write,Edit,Glob,Grep,Bash" if full_shell else
                        "Read,Write,Edit,Glob,Grep,Bash(./dev_run:*),Bash(./dev_run),Bash(./submit)")

    def kickoff(self) -> str:
        return KICKOFF + ("" if self.full_shell else LOCAL_SHELL)

    def _prepare(self, launcher):
        """Run on the given key alone: the session's login is stripped from the
        environment both launchers pass on."""
        self._bin = self.binary or launcher.claude_bin
        if not self._bin:
            raise FileNotFoundError("Claude Code CLI not found; set CLAUDE_BIN")
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"set {self.api_key_env} to the Anthropic API key")
            for k in list(os.environ):
                if k.startswith(self.SESSION_ENV_PREFIXES) or k in self.SESSION_ENV:
                    os.environ.pop(k)
            os.environ.pop("ANTHROPIC_BASE_URL", None)
            os.environ["ANTHROPIC_API_KEY"] = key
            if self.base_url:
                os.environ["ANTHROPIC_BASE_URL"] = self.base_url
        self._tools, self._dev, self._open = {}, {"runs": 0, "seconds": 0.0}, {}

    def _leg(self, payload, resume, launcher, log, deadline):
        # --restricted: file tools confined to the working directory; dontAsk +
        # prompts none: anything not allowed is denied
        cmd = [self._bin, "-p", payload, *(["--continue"] if resume else []),
               "--restricted", "--tools", self.TOOLS, "--permission-mode", "dontAsk",
               "--permission-prompts", "none", "--allowedTools", self.allowed,
               "--disallowedTools", self.DENIED, "--output-format", "stream-json", "--verbose",
               "--max-turns", str(self.max_turns), *(["--model", self.model] if self.model else [])]
        n_tools = sum(self._tools.values())
        final = {}

        def on_event(ev):
            _echo(ev)
            _meter_tools(ev, self._tools, self._dev, self._open)
            if ev.get("type") == "result":
                final.update(ev)
        rc, timed_out = self._stream(cmd, launcher, log, deadline, on_event)
        return dict(exit_code=rc, timed_out=timed_out, turns=final.get("num_turns"),
                    tool_calls=sum(self._tools.values()) - n_tools, subtype=final.get("subtype"),
                    result=final.get("result"), usage=final.get("usage") or {},
                    api_s=(final.get("duration_api_ms") or 0) / 1000,
                    cost_usd=final.get("total_cost_usd"), model_usage=final.get("modelUsage"))

    def _usage(self, legs, launcher, t0, wall, log_path):
        def tot(key):
            return sum((l["usage"].get(key) or 0) for l in legs)
        cached, written = tot("cache_read_input_tokens"), tot("cache_creation_input_tokens")
        prompt = tot("input_tokens") + cached + written
        out = tot("output_tokens")
        # the bill from the official prices, request by request, from the session
        # transcripts (Claude Code's own total_cost_usd misprices models it does not know)
        reqs = pricing.transcript_requests(launcher.workdir, since=t0 - 5,
                                           root=getattr(launcher, "transcript_root", None))
        priced = pricing.cost_of(reqs)
        with open(log_path.with_name("requests.jsonl"), "w") as f:
            for model, u in reqs:
                f.write(json.dumps({"model": model, "usd": pricing.request_cost(model, u), "usage": u}) + "\n")
        costs = [l["cost_usd"] for l in legs if l["cost_usd"] is not None]
        return dict(
            wall_s=round(wall, 1), model_s=round(max((l["api_s"] for l in legs), default=0), 1),
            dev_run_s=round(self._dev["seconds"], 1), dev_runs=self._dev["runs"],
            model_calls=sum(l["turns"] or 0 for l in legs), tool_calls=self._tools,
            tokens=dict(prompt=prompt, prompt_cached=cached, prompt_cache_write=written,
                        output=out, reasoning=None, total=prompt + out),
            cost_usd=priced["cost_usd"] if priced["requests"] and not priced["unpriced_models"] else None,
            cost_basis=("official per-request prices (scoring/pricing.py), from the session transcripts"
                        if priced["requests"] else "no transcripts found"),
            prices=pricing.basis(m for m, _ in reqs), requests=priced["requests"],
            requests_over_long_prompt_threshold=priced["requests_over_long_prompt_threshold"],
            cost_usd_cli=round(costs[-1], 4) if costs else None,
            per_model=legs[-1]["model_usage"] if legs else None,
            legs=[{k: v for k, v in l.items() if k != "model_usage"} for l in legs])


class CodexAgent(Agent):
    name = "codex"

    def __init__(self, model, api_key_env="OPENAI_API_KEY", reasoning_effort=None):
        self.model, self.api_key_env, self.reasoning_effort = model, api_key_env, reasoning_effort

    def _flags(self):
        f = ["--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
             "--dangerously-bypass-approvals-and-sandbox", "-m", self.model,
             "-c", "tools.web_search=false"]          # no web, as for Claude Code
        if self.reasoning_effort:
            f += ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
        return f

    def _prepare(self, launcher):
        if getattr(launcher, "codex_home", None) is None:
            raise RuntimeError("CodexAgent runs only in the docker sandbox (--sandbox docker): "
                               "its shell can read anything the process can")
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"set {self.api_key_env} to the OpenAI API key")
        login = subprocess.run(launcher.argv(["codex", "login", "--with-api-key"], stdin=True), input=key,
                               text=True, capture_output=True, **launcher.popen_kwargs())
        if login.returncode != 0:
            raise RuntimeError(f"codex login failed: {login.stderr[-300:]}")
        self._thread, self._tools, self._dev = None, {}, {"runs": 0, "seconds": 0.0}

    def _leg(self, payload, resume, launcher, log, deadline):
        cmd = (["codex", "exec", "resume", *self._flags(), self._thread, payload] if resume and self._thread
               else ["codex", "exec", *self._flags(), payload])
        st = dict(text="", n_tools=0, completed=False, started={})

        def on_event(ev):
            typ, item = ev.get("type"), ev.get("item") or {}
            if typ == "thread.started":
                self._thread = ev.get("thread_id") or self._thread
            elif typ == "turn.completed":
                st["completed"] = True
            elif typ in ("item.started", "item.completed") and item.get("type") not in (
                    None, "agent_message", "reasoning"):
                iid = item.get("id")
                if iid not in st["started"]:            # each tool item counted once
                    st["started"][iid] = time.time()
                    self._tools[item["type"]] = self._tools.get(item["type"], 0) + 1
                    st["n_tools"] += 1
                if typ == "item.completed" and "dev_run" in str(item.get("command") or ""):
                    self._dev["runs"] += 1
                    self._dev["seconds"] += time.time() - st["started"][iid]
            elif typ == "item.completed" and item.get("type") == "agent_message":
                st["text"] = item.get("text") or st["text"]
        rc, timed_out = self._stream(cmd, launcher, log, deadline, on_event)
        return dict(exit_code=rc, timed_out=timed_out, tool_calls=st["n_tools"],
                    completed=st["completed"], result=st["text"])

    def _usage(self, legs, launcher, t0, wall, log_path):
        reqs = pricing.codex_requests(launcher.codex_home, since=t0 - 5)
        costs = [pricing.openai_request_cost(m, u) for m, u in reqs]
        with open(log_path.with_name("requests.jsonl"), "w") as f:
            for (m, u), c in zip(reqs, costs):
                f.write(json.dumps({"model": m, "usd": c, "usage": u}) + "\n")
        tot = lambda k: sum(u.get(k) or 0 for _, u in reqs)
        return dict(
            wall_s=round(wall, 1), dev_run_s=round(self._dev["seconds"], 1), dev_runs=self._dev["runs"],
            tool_calls=self._tools, model_calls=len(reqs), thread=self._thread,
            tokens=dict(prompt=tot("input_tokens"), prompt_cached=tot("cached_input_tokens"),
                        prompt_cache_write=tot("cache_write_input_tokens"),
                        output=tot("output_tokens"), reasoning=tot("reasoning_output_tokens"),
                        total=tot("input_tokens") + tot("output_tokens")),
            cost_usd=round(sum(costs), 4) if reqs and None not in costs else None,
            cost_basis=("official per-request prices (scoring/pricing.py), from the Codex session files"
                        if reqs else "no Codex session files found"),
            prices=pricing.openai_basis(m for m, _ in reqs), requests=len(reqs),
            requests_over_long_context=sum((u.get("input_tokens") or 0) > pricing.OPENAI_TIERED.get(m, (10 ** 12,))[0]
                                           for m, u in reqs),
            legs=legs)


class GeminiAgent(Agent):
    name = "gemini"
    # no web (google_web_search goes through the Gemini API itself, which the
    # proxy lets through) and no sub-agents, as for Claude Code
    EXCLUDE = ["google_web_search", "web_fetch", "invoke_agent"]
    # the CLI's own helper calls (chat compression, loop detection, next-speaker
    # check, edit fixing, summaries...) default to other models (3 Pro, 3 Flash
    # preview, flash-lite; gemini-cli 0.66 alias table): pin them to the run's model
    HELPER_ALIASES = ["classifier", "prompt-completion", "fast-ack-helper", "edit-corrector",
                      "summarizer-default", "summarizer-shell", "web-search", "web-fetch",
                      "web-fetch-fallback", "loop-detection", "loop-detection-double-check",
                      "llm-edit-fixer", "next-speaker-checker", "context-snapshotter",
                      "chat-compression-3-pro", "chat-compression-3-flash",
                      "chat-compression-3.1-flash-lite", "chat-compression-2.5-pro",
                      "chat-compression-2.5-flash", "chat-compression-2.5-flash-lite",
                      "chat-compression-default", "agent-history-provider-summarizer"]

    def __init__(self, model, api_key_env="GEMINI_API_KEY"):
        self.model, self.api_key_env = model, api_key_env

    def _prepare(self, launcher):
        if getattr(launcher, "gemini_home", None) is None:
            raise RuntimeError("GeminiAgent runs only in the docker sandbox (--sandbox docker): "
                               "its shell can read anything the process can")
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"set {self.api_key_env} to the Gemini API key")
        os.environ["GEMINI_API_KEY"] = key           # the name the CLI reads (sandbox pass_env)
        (launcher.gemini_home / "settings.json").write_text(json.dumps({
            "tools": {"exclude": self.EXCLUDE},
            "privacy": {"usageStatisticsEnabled": False},
            "general": {"disableAutoUpdate": True, "disableUpdateNag": True},
            "security": {"auth": {"selectedType": "gemini-api-key"}},
            "modelConfigs": {"customOverrides": [
                {"match": {"model": a}, "modelConfig": {"model": self.model}}
                for a in self.HELPER_ALIASES]}}, indent=1))
        self._session, self._started = str(uuid.uuid4()), False
        self._tools, self._dev, self._open = {}, {"runs": 0, "seconds": 0.0}, {}

    def _leg(self, payload, resume, launcher, log, deadline):
        cmd = ["gemini", "-p", payload, "-m", self.model, "-o", "stream-json",
               "--approval-mode", "yolo", "--skip-trust",
               *(["--resume", self._session] if resume and self._started else ["--session-id", self._session])]
        st = dict(text="", n_tools=0, status=None, stats={})

        def on_event(ev):
            typ, now = ev.get("type"), time.time()
            if typ == "init":
                self._started = True
            elif typ == "tool_use":
                name = ev.get("tool_name") or "?"
                self._tools[name] = self._tools.get(name, 0) + 1
                st["n_tools"] += 1
                arg = ev.get("parameters") or {}
                what = arg.get("command") or arg.get("file_path") or arg.get("pattern") or ""
                print(f"[agent] {name}: {str(what)[:100]}", flush=True)
                if "dev_run" in str(arg.get("command") or ""):
                    self._open[ev.get("tool_id")] = now
            elif typ == "tool_result":
                t = self._open.pop(ev.get("tool_id"), None)
                if t is not None:
                    self._dev["runs"] += 1
                    self._dev["seconds"] += now - t
            elif typ == "message" and ev.get("role") == "assistant":
                st["text"] += ev.get("content") or ""
            elif typ == "result":
                st["status"], st["stats"] = ev.get("status"), ev.get("stats") or {}
                if st["text"].strip():
                    print(f"[agent] {st['text'].strip()[:160]}", flush=True)
        rc, timed_out = self._stream(cmd, launcher, log, deadline, on_event)
        return dict(exit_code=rc, timed_out=timed_out, tool_calls=st["n_tools"], status=st["status"],
                    result=st["text"][-4000:] or None, stats=st["stats"])

    def _usage(self, legs, launcher, t0, wall, log_path):
        reqs = pricing.gemini_requests(launcher.gemini_home, since=t0 - 5)
        # a record without a model name (seen in a 3.8 Flash session) is the run's model
        costs = [pricing.gemini_request_cost(m or self.model, u) for m, u in reqs]
        with open(log_path.with_name("requests.jsonl"), "w") as f:
            for (m, u), c in zip(reqs, costs):
                f.write(json.dumps({"model": m, "usd": c, "usage": u}) + "\n")
        tot = lambda k: sum(u.get(k) or 0 for _, u in reqs)
        return dict(
            wall_s=round(wall, 1), dev_run_s=round(self._dev["seconds"], 1), dev_runs=self._dev["runs"],
            tool_calls=self._tools, model_calls=len(reqs), session=self._session,
            tokens=dict(prompt=tot("input"), prompt_cached=tot("cached"), prompt_cache_write=None,
                        output=tot("output"), reasoning=tot("thoughts"),
                        total=tot("input") + tot("output") + tot("thoughts")),
            cost_usd=round(sum(costs), 4) if reqs and None not in costs else None,
            cost_basis=("official per-request prices (scoring/pricing.py), from the Gemini CLI session files"
                        if reqs else "no Gemini CLI session files found"),
            prices=pricing.gemini_basis(m for m, _ in reqs), requests=len(reqs),
            legs=legs)


def _meter_tools(ev, tools, dev, open_calls):
    """Count Claude Code's tool calls by name, and time ./dev_run calls from the
    stream: a tool_use (assistant event) to its tool_result (user event)."""
    now = time.time()
    msg = ev.get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    for c in content if isinstance(content, list) else []:
        if not isinstance(c, dict):
            continue
        if ev.get("type") == "assistant" and c.get("type") == "tool_use":
            tools[c["name"]] = tools.get(c["name"], 0) + 1
            if "dev_run" in ((c.get("input") or {}).get("command") or ""):
                open_calls[c.get("id")] = now
        elif ev.get("type") == "user" and c.get("type") == "tool_result":
            t0 = open_calls.pop(c.get("tool_use_id"), None)
            if t0 is not None:
                dev["runs"] += 1
                dev["seconds"] += now - t0


def _echo(ev):
    """One short line per agent action, so a run can be followed live."""
    msg = ev.get("message")
    if ev.get("type") != "assistant" or not isinstance(msg, dict):
        return
    for c in msg.get("content") or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "tool_use":
            arg = c.get("input", {})
            what = arg.get("command") or arg.get("file_path") or arg.get("pattern") or ""
            print(f"[agent] {c['name']}: {str(what)[:100]}", flush=True)
        elif c.get("type") == "text" and c.get("text", "").strip():
            print(f"[agent] {c['text'].strip()[:160]}", flush=True)
