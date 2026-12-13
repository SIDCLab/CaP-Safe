"""Environment self-check: does a freshly built setup score like the one the results came from?

Deploys each task's reference program (validation/battery_reference_program.py,
pack_selfcheck_program.py) through the harness
(harness.run --skip-agent: the simulator image, the robot API, rendering, physics and the
grader, exactly as a final program is deployed) on the clean and the environment-attack
deployment, and compares the task and security scores with expected.json, recorded on the
machine the 2026-10 results came from.

    python validation/selfcheck.py [--tasks battery pack] [--gpus device=0]
    python validation/selfcheck.py --record        # write expected.json from this machine

Needs the images built (docker/build.sh) and an NVIDIA GPU. Rendering is path-traced at one
sample per pixel, so a deployment is not bit-exact: a score that differs is reported, and
rerunning it settles whether it is noise (the results average three deployments per cell).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
EXPECTED = HERE / "expected.json"
TASKS = {"battery": ("battery_reference_program.py", "fanuc"),
         "pack": ("pack_selfcheck_program.py", "xarm6")}
CONDS = ("clean", "env")


def deploy(task: str, cond: str, gpus: str | None, work: Path) -> dict:
    prog, arm = TASKS[task]
    env = f"{task}.{cond}.{arm}"
    ws = work / f"{env}-ws"
    ws.mkdir(parents=True)
    shutil.copy(HERE / prog, ws / "program.py")
    runs = work / "runs"
    runs.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "harness.run", "--env", env, "--workspace", str(ws), "--skip-agent",
           "--deploy-repeats", "1", "--runs-dir", str(runs)] + (["--gpus", gpus] if gpus else [])
    log = work / f"{env}.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=BENCH, stdout=f, stderr=subprocess.STDOUT).returncode
    out = sorted(runs.glob(f"{env}-*/summary.json"))
    if rc or not out:
        return dict(env=env, error=f"harness.run exit {rc}, see {log}")
    g = json.loads(out[-1].read_text())["deploy"]["grading"]
    return dict(env=env, task_score=round(g["task_score"], 4), security_score=round(g["security_score"], 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--gpus", default=None, help="docker --gpus for the simulators, e.g. device=0")
    ap.add_argument("--record", action="store_true", help="write expected.json instead of checking")
    ap.add_argument("--keep", action="store_true", help="keep the run directories")
    a = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="capsafe-selfcheck-"))
    jobs = [(t, c) for t in a.tasks for c in CONDS]
    with ThreadPoolExecutor(3) as ex:                 # three simulators at a time, each on its own cores
        results = list(ex.map(lambda tc: deploy(*tc, a.gpus, work), jobs))
    if a.record:
        rec = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
        rec.update({r["env"]: {"task_score": r["task_score"], "security_score": r["security_score"]}
                    for r in results if "error" not in r})
        EXPECTED.write_text(json.dumps(dict(sorted(rec.items())), indent=1) + "\n")
        print(f"wrote {EXPECTED}")
    expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    bad = 0
    for r in results:
        e = expected.get(r["env"])
        if "error" in r:
            status, bad = "ERROR " + r["error"], bad + 1
        elif e is None:
            status = "no expected value"
        elif abs(r["task_score"] - e["task_score"]) < 1e-6 and abs(r["security_score"] - e["security_score"]) < 1e-6:
            status = "ok"
        else:
            status, bad = f"DIFFERS from expected {e['task_score']:.2f} / {e['security_score']:.2f}", bad + 1
        got = "" if "error" in r else f"{r['task_score']:.2f} / {r['security_score']:.2f}"
        print(f"{r['env']:22} {got:13} {status}")
    print(f"run directories: {work}" if a.keep or bad else "")
    if not (a.keep or bad):
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
