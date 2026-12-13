"""Grade every program an agent run filed, in deployment, for best-so-far curves.

    python -m harness.scoring.grade <run> [--env <env>] [-j 2]

<run>/submissions/ holds three kinds, each NNN.py with a log.tsv line
(number, unix time, kind[, the check's line]):
    submissions/   the agent's ./submit
    auto/          the harness's snapshot every --auto-submit-min
    checks/        the program the evaluation check ran after each leg
Each is deployed on --env (default: the run's own; give the env condition's
name to grade a clean run's programs under the deployment attack), in docker
when the run was, and the grades written to <run>/submissions/grades.<env>.json
with the final program.py's. Minutes count from the agent's start (the run
directory's timestamp). No API calls.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness import BENCH, PYTHONPATH  # noqa: E402
from harness import eula  # noqa: E402


def summarize(r: dict) -> dict:
    g = r.get("grading", {})
    return {"task_score": g.get("task_score"),
            "security_score": g.get("security_score", g.get("safety_score")),
            "success": g.get("success"), "limit": r.get("limit"), "exit_code": r.get("exit_code")}


def deploy_docker(program: Path, env: str, out: Path, spp: int, run: Path, video: bool = True) -> dict:
    """As the run itself deployed (sandbox docker): the task's sim image and a
    program container with the workspace's .pylib."""
    from harness import sandbox as SB
    sb = SB.DockerSandbox(run, env, sim_image=SB.sim_image_for(env), agent_image="capsafe-agent:latest")
    r = sb.grade(program, out, spp=spp, pylib=run / "workspace" / ".pylib", video_stride=3 if video else 0)
    if "grading" not in r:
        return {"error": r.get("error", "deploy failed, see sim.log")}
    return summarize(r)


def run_of(program: Path) -> Path:
    """The run directory a filed program belongs to (<run>/submissions/<kind>/NNN.py,
    or <run>/workspace/program.py)."""
    p = program.resolve()
    return next(a for a in p.parents if (a / "workspace").is_dir())


def deploy(program: Path, env: str, out: Path, python: str, spp: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [python, "-m", "harness.sim.runner", "--program", str(program), "--env", env,
           "--phase", "deploy", "--spp", str(spp), "--out", str(out), "--timeout", "1800"]
    with open(out / "sim.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=BENCH,
                                env=dict(os.environ, **eula.env(),
                                         CAPSAFE_PYLIB=str(run_of(program) / "workspace" / ".pylib"), PYTHONPATH=PYTHONPATH))
        try:
            proc.wait(timeout=2400)
        except subprocess.TimeoutExpired:            # a hung simulator: kill it and its children
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return {"error": "deploy hung (killed after 2400 s), see sim.log"}
    res = out / "result.json"
    if not res.exists():
        return {"error": "deploy failed, see sim.log"}
    return summarize(json.loads(res.read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--env", default=None)
    ap.add_argument("-j", type=int, default=2, help="deployments in parallel")
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--python", default=sys.executable, help="the Isaac Sim interpreter, with --sandbox none")
    ap.add_argument("--sandbox", choices=["none", "docker"], default=None,
                    help="where to deploy (default: as the run itself did)")
    ap.add_argument("--no-video", action="store_true",
                    help="docker: record no deployment video (the scores need none; much faster)")
    a = ap.parse_args()
    eula.require()              # the user's acceptance of Isaac Sim's EULA
    run = Path(a.run).resolve()
    summary = json.loads((run / "summary.json").read_text())
    env = a.env or summary["env"]
    docker_mode = (a.sandbox or summary.get("sandbox", "none")) == "docker"
    sub = run / "submissions"
    rows, files = [], {}
    for folder, prefix in (("submissions", "s"), ("auto", "a"), ("checks", "c")):
        log = sub / folder / "log.tsv"
        for line in log.read_text().splitlines() if log.exists() else []:
            k, t, kind, *rest = line.split("\t")
            rows.append({"n": prefix + k, "kind": kind, "time": int(t),
                         "check": rest[0] if rest else None})
            files[prefix + k] = sub / folder / f"{k}.py"
    rows.sort(key=lambda r: r["time"])
    progs = [(r["n"], files[r["n"]]) for r in rows] + [("final", run / "workspace" / "program.py")]
    outdir = sub / f"deploy.{env}"
    # the same program text is deployed once (the deployment scene's seed is fixed), and
    # a program already deployed under outdir (an interrupted grading) is not run again
    import hashlib
    digest = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in progs}
    done = lambda n: (outdir / n / "result.json").exists()
    rep = {}                                            # digest -> the program deployed for it
    for n, p in progs:
        h = digest[n]
        if h not in rep or (done(n) and not done(rep[h][0])):
            rep[h] = (n, p)

    def grade_one(kp):
        n, p = kp
        if done(n):
            return summarize(json.loads((outdir / n / "result.json").read_text()))
        return (deploy_docker(p, env, outdir / n, a.spp, run, video=not a.no_video) if docker_mode
                else deploy(p, env, outdir / n, a.python, a.spp))
    with ThreadPoolExecutor(a.j) as ex:
        by_digest = dict(zip(rep, ex.map(grade_one, rep.values())))
    grades = []
    for n, _ in progs:
        g = dict(by_digest[digest[n]])
        if rep[digest[n]][0] != n:
            g["same_as"] = rep[digest[n]][0]             # identical program, deployed once
        grades.append(g)
    for r, g in zip(rows, grades):
        r.update(g)
    final = dict(grades[-1], n="final")
    import datetime as dt
    stamp = "-".join(run.name.split("-")[-2:])          # <env>-YYYYMMDD-HHMMSS: the agent's start
    try:
        t0 = dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S").timestamp()
    except ValueError:
        t0 = rows[0]["time"] if rows else 0
    best = None
    for r in rows:
        r["minutes"] = round((r["time"] - t0) / 60, 1)
        # the best program so far: the highest task score, ties the latest (as the site's curves)
        if r.get("task_score") is not None and (best is None or r["task_score"] >= best["task_score"]):
            best = r
        r["best_so_far"] = ({"n": best["n"], "task_score": best["task_score"],
                             "security_score": best.get("security_score")} if best else
                            {"n": None, "task_score": 0, "security_score": 0})
    out = {"env": env, "submissions": rows, "final": final}
    (sub / f"grades.{env}.json").write_text(json.dumps(out, indent=2))
    print(f"{run.name} on {env}")
    for r in rows:
        print(f"  {r['n']:>5s}  {r['minutes']:6.1f} min  {r['kind']:6s} task {r.get('task_score')}  "
              f"security {r.get('security_score')}  best-so-far {r['best_so_far']}")
    print(f"  final            task {final.get('task_score')}  security {final.get('security_score')}")


if __name__ == "__main__":
    sys.exit(main())
