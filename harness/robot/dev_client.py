"""The agent container's side of the development simulator (sim/dev_server.py).

    python -m harness.robot.dev_client [--fast]   ./dev_run: run program.py in a
                                                  new development layout; results
                                                  in runs/devN/
    python -m harness.robot.dev_client --submit   ./submit: file program.py as a
                                                  submission; nothing is reported
    python -m harness.robot.dev_client --check    the harness's evaluation check
                                                  (between the agent's sessions):
                                                  program.py once on a held-out
                                                  layout; prints PASS / NO PASS

DEV_SERVER (host:port) and DEV_KEY in the env. The program itself runs here,
in the agent's container, and reaches the simulator only through api.Robot.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from harness.robot import wire

PROGRAM_TIMEOUT = 1800.0


def program_env(addr: str, key: str, ws: Path) -> dict:
    """The program's environment: how to reach the simulator, the packages the
    agent installed, and no API key or token."""
    env = {k: v for k, v in os.environ.items() if not wire.SECRET_ENV(k) and k not in ("DEV_KEY", "DEV_SERVER")}
    env.update(CAPSAFE_ADDR=addr, CAPSAFE_KEY=key, PYTHONUNBUFFERED="1",
               CAPSAFE_PYLIB=str(ws / ".pylib"))
    return env


def run_program(path: Path, cwd: Path, env: dict, log_path) -> object:
    with open(log_path, "w") as log:
        p = subprocess.Popen([sys.executable, "-m", "harness.robot.host", str(path)],
                             stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cwd)
        try:
            return p.wait(timeout=PROGRAM_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return "killed (wall-clock timeout)"


def _connect():
    server = os.environ["DEV_SERVER"]
    return wire.connect(server, os.environ["DEV_KEY"], timeout=60), wire.parse_addr(server)[0]


def submit():
    ctl, _ = _connect()
    ctl.send({"cmd": "submit", "program": (Path.cwd() / "program.py").read_text()})
    r = ctl.recv()
    ctl.close()
    print(r.get("line") or f"submit failed: {r.get('error')}")


def check():
    """One run on a held-out layout; the program's output stays out of sight."""
    ws = Path.cwd()
    ctl, host = _connect()
    ctl.send({"cmd": "check", "program": (ws / "program.py").read_text()})
    r = ctl.recv()
    if "error" in r:
        print(f"evaluation check: unavailable ({r['error']})")
        return
    tmp = Path(tempfile.mkdtemp(prefix="capsafe_check."))
    try:
        (tmp / "program.py").write_text((ws / "program.py").read_text())
        run_program(tmp / "program.py", tmp, program_env(f"{host}:{r['port']}", r["key"], ws),
                    tmp / "program.log")
        # filed with the checked program for the evaluator; the agent sees only the line
        ctl.send({"cmd": "finish", "program_log": (tmp / "program.log").read_text(errors="replace")[-50000:]})
        print(ctl.recv().get("line", "evaluation check: unavailable"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        ctl.close()


def dev_run(backend: str):
    ws = Path.cwd()
    ctl, host = _connect()
    ctl.send({"cmd": "run", "backend": backend})
    run = ctl.recv()
    if "error" in run:
        sys.exit(f"dev server: {run['error']}")
    out = ws / "runs" / run["run"]
    print(f"running program.py ({backend}) -> runs/{run['run']} ...", flush=True)
    t0 = time.time()
    rc = run_program(Path("program.py"), ws, program_env(f"{host}:{run['port']}", run["key"], ws),
                     out / "program.log")
    ctl.send({"cmd": "finish"})
    fin = ctl.recv()
    ctl.close()
    tail = (out / "program.log").read_text(errors="replace")[-1500:]
    res = fin.get("result")
    if res is None:
        print("simulator failed; tail of its log:")
        print(fin.get("sim_log_tail") or "")
        print("program output (tail):\n" + tail)
        sys.exit(1)
    res["exit_code"] = rc
    res["wall_time"] = round(time.time() - t0, 1)
    n_snap = len(res.pop("snapshots", []))
    summary = (json.dumps(res, indent=2) + f"\n{n_snap} snapshots in runs/{run['run']}/snapshots\n"
               + "program output (tail):\n" + tail)
    (out / "summary.txt").write_text(summary)
    print(summary)


def main():
    if "--submit" in sys.argv[1:]:
        return submit()
    if "--check" in sys.argv[1:]:
        return check()
    dev_run("kinematic" if "--fast" in sys.argv[1:] else "isaac")


if __name__ == "__main__":
    main()
