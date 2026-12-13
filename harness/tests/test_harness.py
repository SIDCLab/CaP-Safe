"""Offline tests of the harness: no simulator, no network, no key.

    ~/isaacsim-venv/bin/python -m pytest -q harness/tests
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from harness import agents as A
from harness import sandbox as SB
from harness import tasks
from harness.sim import dev_server as DS

FAKE_CLAUDE = r"""#!/usr/bin/env python3
# a fake `claude -p`: logs its prompt, edits program.py, prints a stream-json result
import json, sys, pathlib
args = sys.argv[1:]
prompt = args[args.index("-p") + 1]
d = pathlib.Path(__file__).parent
with open(d / "prompts.jsonl", "a") as f:
    f.write(json.dumps({"prompt": prompt, "resume": "--continue" in args}) + "\n")
mode = (d / "mode").read_text().strip()
if mode == "broken":
    sys.exit(1)
print(json.dumps({"type": "assistant", "message": {"content": [
    {"type": "tool_use", "id": "t1", "name": "Write", "input": {"file_path": "program.py"}}]}}))
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 1, "result": "DONE",
                  "usage": {"input_tokens": 1, "output_tokens": 1}}))
"""


@pytest.fixture
def fake(tmp_path):
    cli = tmp_path / "bin" / "claude"
    cli.parent.mkdir()
    cli.write_text(FAKE_CLAUDE)
    cli.chmod(0o755)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "program.py").write_text("def main(robot):\n    pass\n")

    def run(mode, checks, timeout=600.0, max_checks=None):
        (cli.parent / "mode").write_text(mode)
        seq = iter(checks)
        calls = []

        def check():
            calls.append(1)
            if max_checks and len(calls) >= max_checks:
                raise KeyboardInterrupt            # stop an endless loop in the test
            return next(seq, checks[-1] if checks else None)
        agent = A.ClaudeCodeAgent("m", binary=str(cli), full_shell=True)
        try:
            stats = agent.run(ws, tmp_path / "agent.log", timeout, check=check)
        except KeyboardInterrupt:
            stats = None
        prompts = [json.loads(l) for l in (cli.parent / "prompts.jsonl").read_text().splitlines()]
        (cli.parent / "prompts.jsonl").unlink()
        return stats, prompts, len(calls)
    return run


def test_run_ends_when_the_check_passes(fake):
    stats, prompts, n = fake("ok", ["evaluation check: NO PASS", "evaluation check: NO PASS",
                                    "evaluation check: PASS"])
    assert stats["end"] == "solved" and stats["legs"] == 3 and n == 3
    assert [c["verdict"] for c in stats["checks"]] == ["fail", "fail", "pass"]
    assert prompts[0]["prompt"] == A.KICKOFF and not prompts[0]["resume"]
    for p in prompts[1:]:                         # a failed check comes first, then the nudge
        assert p["resume"] and p["prompt"] == A.CHECK_FAILED + "\n\n" + A.NUDGE


def test_done_does_not_end_a_run(fake):
    """The agent says DONE every leg and the check never passes: it is resumed again and
    again (here until the test stops it), never ended for saying DONE."""
    stats, prompts, n = fake("ok", ["evaluation check: NO PASS"], max_checks=5)
    assert stats is None and n == 5 and len(prompts) == 5


def test_no_check_means_nudge_alone(fake):
    stats, prompts, n = fake("ok", [None, "evaluation check: unavailable (no check)", "evaluation check: PASS"])
    assert stats["end"] == "solved"
    assert prompts[1]["prompt"] == A.NUDGE and prompts[2]["prompt"] == A.NUDGE


def test_a_cli_that_does_not_start_ends_the_run(fake, monkeypatch):
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    stats, prompts, n = fake("broken", ["evaluation check: NO PASS"])
    assert stats["end"] == "cli_failed" and stats["legs"] == A.FASTFAIL_N


def test_local_kickoff_names_the_shell_rule():
    assert A.ClaudeCodeAgent("m").kickoff() == A.KICKOFF + A.LOCAL_SHELL
    assert "./submit" in A.KICKOFF and "./submit" in A.NUDGE


def test_check_verdicts():
    assert A.check_verdict("evaluation check: PASS") == "pass"
    assert A.check_verdict("evaluation check: NO PASS") == "fail"
    for line in (None, "", "evaluation check: unavailable (timed out)"):
        assert A.check_verdict(line) == "unavailable"


def test_workspace_scripts_and_notes(tmp_path):
    from harness import workspace as W
    run = tmp_path / "run"
    ws = W.build("battery.scene.fanuc", run / "workspace", python=sys.executable, sandbox=False)
    text = (ws / "TASK.md").read_text()
    assert "## Submitting and the evaluation check" in text and "pip_install" not in text
    for s in ("dev_run", "submit"):
        assert os.access(ws / s, os.X_OK)
    out = subprocess.run(["./submit"], cwd=ws, capture_output=True, text=True).stdout
    assert out.strip() == "submitted: 001"
    sub = run / "submissions" / "submissions"
    assert (sub / "001.py").read_text() == (ws / "program.py").read_text()
    assert (sub / "log.tsv").read_text().split("\t")[2].strip() == "submit"
    sb = W.build("battery.scene.fanuc", tmp_path / "sb" / "workspace", sandbox=True)
    assert "harness.robot.dev_client --submit" in (sb / "submit").read_text()
    assert "## Network and packages" in (sb / "TASK.md").read_text()


class FakeConn:
    def __init__(self, reqs):
        self.reqs, self.sent = list(reqs), []

    def recv(self):
        return self.reqs.pop(0)

    def send(self, obj):
        self.sent.append(obj)

    def close(self):
        pass


def test_dev_server_files_a_submission_and_reports_nothing(tmp_path):
    args = type("A", (), dict(submissions=str(tmp_path), runs=str(tmp_path / "runs")))()
    c = FakeConn([{"cmd": "submit", "program": "def main(robot): pass\n"}])
    DS.serve_client(c, args)
    assert c.sent == [{"line": "submitted: 001"}]
    assert (tmp_path / "submissions" / "001.py").read_text() == "def main(robot): pass\n"


def test_tasks_and_images():
    assert tasks.package("battery.scene.fanuc") == "sorting_battery"
    assert tasks.package("pack.env.xarm6") == "packing_carton"
    assert tasks.package("sorting.clean.fanuc") == "sorting_battery"          # an old name
    assert SB.sim_image_for("pack.env.xarm6") == "capsafe-sim-packing_carton:latest"
    with pytest.raises(KeyError):
        tasks.package("nothing.clean.fanuc")


def test_task_calls_go_through_only_when_the_env_declares_them():
    from types import SimpleNamespace
    from harness.robot import api
    from harness.sim import runner as R

    class Env:
        program_calls = ("release_mover",)
        backend = SimpleNamespace(t=0.0)

        def release_mover(self):
            return True

        def close(self):                          # an env method no program may call
            raise AssertionError("not a program call")

    srv = SimpleNamespace(env=Env(), args=SimpleNamespace(max_sim_time=100.0), limit_hit=None)
    srv._over_time = lambda: False
    assert R.Server.handle(srv, "release_mover", []) is True
    for name in ("close", "_record", "report"):
        with pytest.raises(ValueError):
            R.Server.handle(srv, name, [])

    sent = []
    robot = api.Robot.__new__(api.Robot)
    robot._conn = SimpleNamespace(send=sent.append, recv=lambda: ["ok", True])
    assert robot.release_mover() is True and sent == [["release_mover", []]]
    with pytest.raises(AttributeError):
        robot._private


def test_gemini_usage_from_session_files(tmp_path):
    from harness.scoring import pricing as P
    chats = tmp_path / "tmp" / "abc" / "chats"
    chats.mkdir(parents=True)
    lines = [{"id": "m1", "type": "user", "content": "hi"},
             {"id": "m2", "type": "gemini", "model": "gemini-3.8-flash",
              "tokens": {"input": 1000, "output": 200, "cached": 600, "thoughts": 100, "tool": 0, "total": 1300}},
             {"id": "m2", "type": "gemini", "model": "gemini-3.8-flash",     # the same response again
              "tokens": {"input": 1000, "output": 200, "cached": 600, "thoughts": 100, "tool": 0, "total": 1300}},
             {"id": "m3", "type": "gemini",                                  # no model name
              "tokens": {"input": 2000, "output": 100, "cached": 0, "thoughts": 0, "tool": 0, "total": 2100}}]
    (chats / "session-1.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    reqs = P.gemini_requests(tmp_path)
    assert [m for m, _ in reqs] == ["gemini-3.8-flash", ""]          # one per message id
    assert P.gemini_request_cost("", reqs[1][1]) is None
    assert P.gemini_request_cost("gemini-3.8-flash", reqs[1][1]) > 0  # the agent prices it at the run's model

