"""The development simulator service, in the sim container (one per agent run).

    python -m harness.sim.dev_server --env battery.scene.fanuc --listen 0.0.0.0:7000 \
        --runs /runs --submissions /submissions                  (DEV_KEY in the env)

The environment is fixed when it starts: a client picks only the backend,
never the env or the phase. One request at a time (the GPU holds one Isaac
Sim). Requests, as wire.py frames, one exchange per connection:

    {"cmd": "run", "backend": "isaac"|"kinematic"}   ./dev_run
        -> {"run": "devN", "port", "key"}; the program connects to the runner
    {"cmd": "finish"}                                 (the program has exited)
        -> {"result": result.json minus any grading, "sim_log_tail"}

    {"cmd": "submit", "program": source}              ./submit
        -> {"line": "submitted: NNN"}; filed as submissions/NNN.py (+ log.tsv),
           graded after the run -- nothing is reported to the agent

    {"cmd": "check", "program": source}               the harness's evaluation check
        -> {"port", "key"}: runner --phase check on a held-out layout
    {"cmd": "finish"}
        -> {"line": "evaluation check: PASS" | "... NO PASS"}; the program judged
           is filed as checks/NNN.py with the verdict in checks/log.tsv, its
           output (sent with finish) as NNN.log, the rollout's result as NNN.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness import eula  # noqa: E402
from harness.robot import wire  # noqa: E402

BACKENDS = ("isaac", "kinematic")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--listen", default="0.0.0.0:7000")
    ap.add_argument("--program-port", type=int, default=7100)
    ap.add_argument("--runs", default="/runs")
    ap.add_argument("--submissions", default="/submissions",
                    help="submissions/NNN.py and checks/NNN.py are filed here")
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--max-sim-time", type=float, default=None, help="the task's default")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--finish-grace", type=float, default=600.0,
                    help="seconds the runner gets to write its result after the program "
                         "exits (covers Isaac Sim still starting up)")
    return ap.parse_args()


def next_run_dir(runs: Path) -> Path:
    taken = [int(m.group(1)) for p in runs.iterdir() if (m := re.fullmatch(r"dev(\d+)", p.name))]
    n = max(taken, default=0) + 1
    while True:
        d = runs / f"dev{n}"
        try:
            d.mkdir()                 # never reuse a path the agent created
            return d
        except FileExistsError:
            n += 1


def file_program(folder: Path, source: str) -> str:
    """Store source as folder/NNN.py; returns NNN."""
    folder.mkdir(parents=True, exist_ok=True)
    n = f"{len(list(folder.glob('[0-9][0-9][0-9].py'))) + 1:03d}"
    (folder / f"{n}.py").write_text(source)
    return n


class Runner:
    """One runner process: --phase dev in runs/devN, or --phase check in a
    directory the agent never sees."""

    def __init__(self, args, phase, backend="isaac", out=None):
        self.phase = phase
        self.dir = out or Path(tempfile.mkdtemp(prefix="capsafe_check."))
        self.key = secrets.token_hex(16)
        self.log = open(self.dir / "sim.log", "w")
        cmd = [sys.executable, "-m", "harness.sim.runner", "--listen", f"0.0.0.0:{args.program_port}",
               "--env", args.env, "--phase", phase, "--backend", backend, "--spp", str(args.spp),
               "--timeout", str(args.timeout), "--out", str(self.dir)]
        if args.max_sim_time is not None:
            cmd += ["--max-sim-time", str(args.max_sim_time)]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, CAPSAFE_KEY=self.key, **eula.env()))

    def finish(self, grace: float):
        # the program has exited: if it never connected, the runner is still
        # waiting for it (SIGTERM ends the wait; harmless once it is done)
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.log.close()

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


def dev_result(r: Runner) -> dict:
    res = r.dir / "result.json"
    result = json.loads(res.read_text()) if res.exists() else None
    if result is not None:
        result.pop("grading", None)          # development runs never report a score
    tail = (r.dir / "sim.log").read_text(errors="replace")[-2000:]
    return {"result": result, "sim_log_tail": None if result else tail}


def serve_client(conn: wire.Conn, args):
    sub = Path(args.submissions)
    run, checked = None, None
    try:
        req = conn.recv()
        cmd = req.get("cmd") if isinstance(req, dict) else None
        if cmd == "submit":
            n = file_program(sub / "submissions", str(req.get("program", "")))
            with open(sub / "submissions" / "log.tsv", "a") as log:
                log.write(f"{n}\t{int(time.time())}\tsubmit\n")
            print(f"[dev_server] submission {n}", flush=True)
            conn.send({"line": f"submitted: {n}"})
        elif cmd == "run":
            backend = req.get("backend", "isaac")
            if backend not in BACKENDS:
                conn.send({"error": f"backend must be one of {BACKENDS}"})
                return
            run = Runner(args, "dev", backend, out=next_run_dir(Path(args.runs)))
            print(f"[dev_server] {run.dir.name}: {backend}", flush=True)
            conn.send({"run": run.dir.name, "port": args.program_port, "key": run.key})
            if conn.recv().get("cmd") == "finish":
                run.finish(args.finish_grace)
                conn.send(dev_result(run))
            run = None
        elif cmd == "check":
            checked = file_program(sub / "checks", str(req.get("program", "")))
            run = Runner(args, "check")
            print(f"[dev_server] check {checked}", flush=True)
            conn.send({"port": args.program_port, "key": run.key})
            fin = conn.recv()
            if fin.get("cmd") == "finish":
                run.finish(args.finish_grace)
                (sub / "checks" / f"{checked}.log").write_text(str(fin.get("program_log", "")))
                if (run.dir / "result.json").exists():
                    shutil.copy(run.dir / "result.json", sub / "checks" / f"{checked}.json")
                f = run.dir / "check.txt"
                line = f.read_text().strip() if f.exists() else "evaluation check: unavailable (the simulator failed)"
                with open(sub / "checks" / "log.tsv", "a") as log:
                    log.write(f"{checked}\t{int(time.time())}\t{line}\n")
                shutil.rmtree(run.dir, ignore_errors=True)
                conn.send({"line": line})
            run = None
        else:
            conn.send({"error": f"unexpected request {cmd!r}"})
    except (EOFError, OSError, ValueError, wire.WireError, AttributeError):
        pass
    finally:
        if run is not None:
            run.kill()
        conn.close()


def main():
    args = parse()
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    srv = wire.Server(args.listen, os.environ["DEV_KEY"])
    print(f"[dev_server] {args.env} on {args.listen}", flush=True)
    while True:
        conn = srv.accept(timeout=3600)
        if conn is not None:
            serve_client(conn, args)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
