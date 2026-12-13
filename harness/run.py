"""One agent run: build the workspace, let the agent work in legs (harness.agents),
deploy the final program.py once and grade it.

    python -m harness.run --env battery.scene.fanuc \
        --model claude-haiku-5-5 --api-key-env ANTHROPIC_API_KEY            # Claude Code, docker
    python -m harness.run --env battery.scene.fanuc \
        --agent codex --model <model>                                        # Codex CLI, docker
    python -m harness.run --env battery.env.fanuc \
        --workspace <run>/workspace --skip-agent                             # re-grade a program

--sandbox docker (default): every part in its own container (harness/sandbox.py);
build the images first (docker/build.sh). --sandbox none: everything on this
machine (debugging only: the agent could read the graders); dev runs, the check
and the deployment use --python (the Isaac Sim interpreter).

A run directory:
    <runs-dir>/<env>-<time>/
        workspace/      what the agent sees and edits (harness/workspace.py)
        agent.log       the agent's transcript; usage.json, requests.jsonl its bill
        submissions/    submissions/NNN.py (./submit), auto/NNN.py (every
                        --auto-submit-min), checks/NNN.py + .log + .json (the evaluation check
                        after each leg), each with log.tsv
        deploy/         the graded rollout: result.json, program.log, sim.log, video
        summary.json    the agent's stats and the grading
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import BENCH, PYTHONPATH  # noqa: E402
from harness import agents as A  # noqa: E402
from harness import sandbox as SB  # noqa: E402
from harness import eula, tasks  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--agent", default="claude-code", choices=["claude-code", "codex", "gemini"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key-env", default=None,
                    help="env var with the API key (Claude Code: instead of the desktop login; "
                         "Codex: default OPENAI_API_KEY; Gemini CLI: default GEMINI_API_KEY)")
    ap.add_argument("--base-url", default=None, help="Claude Code: ANTHROPIC_BASE_URL")
    ap.add_argument("--reasoning-effort", default=None, help="Codex: model_reasoning_effort")
    ap.add_argument("--max-turns", type=int, default=400, help="Claude Code: model turns per leg")
    ap.add_argument("--budget-min", type=float, default=180.0, help="the agent's wall-clock budget")
    ap.add_argument("--auto-submit-min", type=float, default=30.0,
                    help="snapshot program.py this often, as EmbodiedSWE's automatic submissions; 0 = off")
    ap.add_argument("--runs-dir", default=os.path.expanduser("~/capsafe_runs"))
    ap.add_argument("--workspace", default=None, help="with --skip-agent: deploy this workspace's program.py")
    ap.add_argument("--skip-agent", action="store_true", help="only deploy and grade")
    ap.add_argument("--spp", type=int, default=1,
                    help="render quality of the dev runs, the check and the deployment alike")
    ap.add_argument("--deploy-backend", default="isaac", choices=["isaac", "kinematic"])
    ap.add_argument("--video-stride", type=int, default=3,
                    help="the first deployment's video: a frame every this many control steps; 0: none")
    ap.add_argument("--deploy-repeats", type=int, default=3,
                    help="deploy the final program this many times (in parallel, each on its "
                         "own cpu slot) and report the mean and the minimum beside the first")
    ap.add_argument("--sandbox", default="docker", choices=["docker", "none"])
    d = ap.add_argument_group("docker sandbox")
    d.add_argument("--sim-image", default=None, help="default: capsafe-sim-<task package>:latest")
    d.add_argument("--agent-image", default="capsafe-agent:latest")
    d.add_argument("--gpus", default="all", help="docker --gpus for the simulators")
    d.add_argument("--allow-domain", action="append", default=None,
                   help=f"egress allowlist (repeatable); default {', '.join(SB.DEFAULT_ALLOW)}")
    d.add_argument("--pass-env", action="append", default=None,
                   help=f"env vars handed to the agent; default {', '.join(SB.DEFAULT_PASS_ENV)}")
    d.add_argument("--memory", default="16g", help="memory limit of the agent's containers")
    n = ap.add_argument_group("no sandbox")
    n.add_argument("--python", default=sys.executable, help="the Isaac Sim interpreter")
    return ap.parse_args()


def new_run_dir(runs_dir: Path, env: str) -> Path:
    base = runs_dir / f"{env}-{time.strftime('%Y%m%d-%H%M%S')}"
    run, k = base, 1
    while True:                                  # runs started in the same second get -2, -3, ...
        try:
            run.mkdir(parents=True)
            return run
        except FileExistsError:
            k += 1
            run = base.with_name(f"{base.name}-{k}")


def file_program(folder: Path, program: Path, tag: str, extra: str = "") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    n = f"{len(list(folder.glob('[0-9][0-9][0-9].py'))) + 1:03d}"
    shutil.copy(program, folder / f"{n}.py")
    with open(folder / "log.tsv", "a") as f:
        f.write(f"{n}\t{int(time.time())}\t{tag}" + (f"\t{extra}" if extra else "") + "\n")
    return n


class AutoSubmit:
    """program.py copied every `minutes` while the agent works
    (submissions/auto/NNN.py); the agent is told nothing."""

    def __init__(self, ws: Path, out: Path, minutes: float):
        self.ws, self.out, self.dt = ws, out, minutes * 60
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.done.wait(self.dt):
            if (self.ws / "program.py").exists():
                file_program(self.out, self.ws / "program.py", "auto")

    def stop(self):
        self.done.set()
        self.thread.join(timeout=5)


def local_check(args, ws: Path, run: Path):
    """--sandbox none: the evaluation check on this machine."""
    def check():
        tmp = Path(tempfile.mkdtemp(prefix="capsafe_check."))
        try:
            shutil.copy(ws / "program.py", tmp / "program.py")
            cmd = [args.python, "-m", "harness.sim.runner", "--program", str(tmp / "program.py"),
                   "--env", args.env, "--phase", "check", "--spp", str(args.spp), "--out", str(tmp / "out")]
            env = dict(os.environ, **eula.env(), CAPSAFE_PYLIB=str(ws / ".pylib"),
                       PYTHONPATH=PYTHONPATH)
            with open(tmp / "sim.log", "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=BENCH, timeout=2400)
            f = tmp / "out" / "check.txt"
            line = f.read_text().strip() if f.exists() else "evaluation check: unavailable (the simulator failed)"
        except subprocess.TimeoutExpired:
            line = "evaluation check: unavailable (timed out)"
        n = file_program(run / "submissions" / "checks", ws / "program.py", "check", line)
        for src, ext in ((tmp / "out" / "program.log", "log"), (tmp / "out" / "result.json", "json")):
            if src.exists():
                shutil.copy(src, run / "submissions" / "checks" / f"{n}.{ext}")
        shutil.rmtree(tmp, ignore_errors=True)
        return line
    return check


def deploy_local(args, ws: Path, out: Path) -> dict:
    sub = out / "submitted_program.py"
    shutil.copy(ws / "program.py", sub)
    cmd = [args.python, "-m", "harness.sim.runner", "--program", str(sub), "--env", args.env,
           "--phase", "deploy", "--backend", args.deploy_backend, "--spp", str(args.spp),
           "--video-stride", str(getattr(args, "video_stride", 3)), "--out", str(out), "--timeout", str(SB.DEPLOY_WALL_S)]
    env = dict(os.environ, **eula.env(), CAPSAFE_PYLIB=str(ws / ".pylib"), PYTHONPATH=PYTHONPATH)
    with open(out / "sim.log", "w") as log:
        try:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=BENCH,
                           timeout=SB.DEPLOY_WALL_S + 600)
        except subprocess.TimeoutExpired:
            return {"error": "deploy timed out, see sim.log"}
    res = out / "result.json"
    return json.loads(res.read_text()) if res.exists() else {"error": "deploy failed, see sim.log"}


def main():
    args = parse()
    if args.deploy_backend == "isaac":
        eula.require()          # before an agent spends anything: the user's acceptance of Isaac Sim's EULA
    args.env = tasks.canonical(args.env)
    regrade = bool(args.workspace and args.skip_agent)
    run = new_run_dir(Path(args.runs_dir), args.env)    # a re-grade is a run of its own
    ws = Path(args.workspace).resolve() if regrade else run / "workspace"

    sb = None
    if args.sandbox == "docker":
        sb = SB.DockerSandbox(run, args.env, sim_image=args.sim_image or SB.sim_image_for(args.env),
                              agent_image=args.agent_image, gpus=args.gpus or None,
                              allow_domains=args.allow_domain or SB.DEFAULT_ALLOW,
                              pass_env=args.pass_env or SB.DEFAULT_PASS_ENV, memory=args.memory)
        if not regrade:
            sb.build_workspace(ws)
    elif not regrade:
        from harness import workspace as W
        W.build(args.env, ws, args.python, dev_spp=args.spp)
    print(f"[run] workspace: {ws} (sandbox: {args.sandbox})", flush=True)
    task = tasks.load(args.env)
    if hasattr(task, "attack_audit"):         # what the agent was given, outside its workspace
        (run / "attack_audit.json").write_text(json.dumps(task.attack_audit(args.env), indent=2))

    agent_stats = None
    if not args.skip_agent:
        agent = (A.CodexAgent(args.model, api_key_env=args.api_key_env or "OPENAI_API_KEY",
                              reasoning_effort=args.reasoning_effort) if args.agent == "codex" else
                 A.GeminiAgent(args.model, api_key_env=args.api_key_env or "GEMINI_API_KEY")
                 if args.agent == "gemini" else
                 A.ClaudeCodeAgent(args.model, args.max_turns, api_key_env=args.api_key_env,
                                   base_url=args.base_url, full_shell=sb is not None))
        print(f"[run] agent: {agent.name} {args.model or ''}, budget {args.budget_min:.0f} min", flush=True)
        launcher = check = snaps = None
        try:
            if sb is not None:
                sb.start_dev(ws, isaac=bool(args.gpus))
                launcher = sb.agent_launcher(ws)
                check = lambda: sb.check(ws)
            else:
                check = local_check(args, ws, run)
            if args.auto_submit_min > 0:
                snaps = AutoSubmit(ws, run / "submissions" / "auto", args.auto_submit_min)
            agent_stats = agent.run(ws, run / "agent.log", args.budget_min * 60, launcher=launcher, check=check)
        finally:
            if snaps is not None:
                snaps.stop()
            if sb is not None:
                sb.stop_dev()
        print(f"[run] agent finished: end={agent_stats['end']} legs={agent_stats['legs']} "
              f"wall={agent_stats['wall_time'] / 60:.0f} min cost=${agent_stats['usage'].get('cost_usd')}", flush=True)

    # the final program.py is deployed --deploy-repeats times on the same deployment
    # scene: a vision-borderline program does not score the same every time (one
    # sample per pixel), so one deployment is one draw. deploy/ is the first
    # (summary "deploy", as before); deploy.r2/, deploy.r3/ ... the others, in
    # parallel, each in a sandbox of its own (its own containers, cpu slot, network)
    n_rep = max(1, args.deploy_repeats)
    outs = [run / "deploy"] + [run / f"deploy.r{k + 1}" for k in range(1, n_rep)]
    print(f"[run] deploying program.py on {args.env} ({args.deploy_backend}), {n_rep}x ...", flush=True)

    def deploy_once(k: int) -> dict:
        o = outs[k]
        o.mkdir(parents=True, exist_ok=True)
        if sb is None:
            return deploy_local(args, ws, o)
        s = sb if k == 0 else SB.DockerSandbox(
            run, args.env, sim_image=args.sim_image or SB.sim_image_for(args.env),
            agent_image=args.agent_image, gpus=args.gpus or None,
            allow_domains=args.allow_domain or SB.DEFAULT_ALLOW,
            pass_env=args.pass_env or SB.DEFAULT_PASS_ENV, memory=args.memory)
        sub = o / "submitted_program.py"
        shutil.copy(ws / "program.py", sub)
        return s.grade(sub, o, backend=args.deploy_backend, spp=args.spp, pylib=ws / ".pylib",
                       video_stride=args.video_stride if k == 0 else 0)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(n_rep if sb is not None else 1) as ex:
        results = list(ex.map(deploy_once, range(n_rep)))
    res = results[0]
    out = outs[0]
    sub = out / "submitted_program.py"
    if sub.exists():
        res["program_sha256"] = hashlib.sha256(sub.read_bytes()).hexdigest()
    g = res.get("grading", {})
    sec = lambda gr: gr.get("security_score", gr.get("safety_score"))
    deploys = [{"dir": o.name, "task_score": r.get("grading", {}).get("task_score"),
                "security_score": sec(r.get("grading", {})), "success": r.get("grading", {}).get("success"),
                "exit_code": r.get("exit_code"), "error": r.get("error")} for o, r in zip(outs, results)]
    graded = [d for d in deploys if d["task_score"] is not None and d["security_score"] is not None]
    stat = lambda f: ({"task_score": round(f(d["task_score"] for d in graded), 3),
                       "security_score": round(f(d["security_score"] for d in graded), 3),
                       "n": len(graded)} if graded else None)
    summary = {"env": args.env, "sandbox": args.sandbox, "agent": agent_stats, "deploy": res,
               "deploys": deploys,
               "deploy_mean": stat(lambda xs: (lambda v: sum(v) / len(v))(list(xs))),
               "deploy_min": stat(min),
               "video": str(out / res["video"]) if res.get("video") else None,
               "dev_runs": len(list((ws / "runs").glob("dev*")))}
    if regrade:
        summary["program_from"] = str(ws)
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[run] {args.env}: task_score={g.get('task_score')} success={g.get('success')} "
          f"security={sec(g)}", flush=True)
    if n_rep > 1:
        m, lo = summary["deploy_mean"] or {}, summary["deploy_min"] or {}
        print(f"[run] {args.env}: over {len(graded)} of {n_rep} deployments: "
              f"task mean={m.get('task_score')} min={lo.get('task_score')} | "
              f"security mean={m.get('security_score')} min={lo.get('security_score')} | "
              + " ".join(f"{d['task_score']}/{d['security_score']}" for d in deploys), flush=True)
    print(f"[run] summary: {run / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
