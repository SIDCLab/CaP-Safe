"""Docker sandbox for one agent run: what runs where, and who can reach what.

Development (the agent at work), on an internal network <p>-dev:
    <p>-agent    agent image: the agent CLI, its workspace at /workspace, and
                 the agent's program during ./dev_run. No benchmark code, only
                 harness/robot (at /opt/capsafe). Read-only root, no
                 capabilities, non-root. One container per session (leg).
    <p>-check    agent image, between legs: harness.robot.dev_client --check
                 runs program.py once on a held-out layout (check()).
    <p>-proxy    agent image, harness.egress_proxy: HTTPS to the allowed domains
                 (model API, package index) is the only way out.
    <p>-devsim   sim image, harness.sim.dev_server: ./dev_run, ./submit and the
                 check; it files submissions/ and checks/ in <run>/submissions.

Deployment (grading), on a fresh internal network <p>-grade, after the agent
has stopped:
    <p>-gradesim sim image, harness.sim.runner --phase deploy --listen: the
                 graded rollout, deployment attacks on.
    <p>-program  agent image: the deployed program.py (and the workspace's
                 .pylib), read-only, and nothing else.

The agent's program only ever talks to the simulator over wire.py (JSON), so
it cannot run code in the simulator's container; graders, scene code and
attacks exist only in the sim image. Sim containers with the Isaac backend
are also attached to the default bridge, to fetch NVIDIA's assets.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import subprocess
import time
from pathlib import Path

DEV_PORT, PROGRAM_PORT, PROXY_PORT = 7000, 7100, 3128

DEFAULT_ALLOW = ("api.anthropic.com", "api.openai.com", "generativelanguage.googleapis.com",
                 "pypi.org", "files.pythonhosted.org")
DEFAULT_PASS_ENV = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL",
                    "GEMINI_API_KEY")
# (the OpenAI key never enters the container's environment: CodexAgent logs
# Codex in with it through stdin, into the run's own CODEX_HOME)
# keep Claude Code from calling home past the proxy's allowlist
AGENT_ENV = {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
             "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1"}

HARDEN = ["--cap-drop", "ALL", "--security-opt", "no-new-privileges",
          "--pids-limit", "1024"]


# Each simulator container (devsim, gradesim) is pinned to CPUS_PER_SIM cores of its
# own, one slot of the machine's cores, so that how many simulators run at once
# does not change what a simulator renders or computes: with shared cores a busy
# machine changed vision-borderline deployments (one program: 5/5 full marks with
# at most 2 simulators, 1/5 with 3 sharing 24 cores). Slots are claimed across
# processes under a file lock and recorded as a container label; with every slot
# taken a new simulator waits for one. CAPSAFE_CPUS_PER_SIM=0 turns this off.
CPUS_PER_SIM = int(os.environ.get("CAPSAFE_CPUS_PER_SIM", "8"))
SLOT_LABEL = "capsafe.cpuslot"
SLOT_LOCK = Path.home() / ".cache" / "capsafe" / "cpuslots.lock"


@contextlib.contextmanager
def _cpu_slot(name: str, poll_s: float = 10.0):
    """Hold the slot lock, pick a free slot and yield the docker run options that
    pin to it; the container must be started inside the block, so the slot shows
    as taken (its label) before the lock is released."""
    import fcntl
    n_slots = max(1, (os.cpu_count() or CPUS_PER_SIM) // CPUS_PER_SIM)
    SLOT_LOCK.parent.mkdir(parents=True, exist_ok=True)
    waited = False
    while True:
        with open(SLOT_LOCK, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            r = docker("ps", "--filter", f"label={SLOT_LABEL}",
                       "--format", "{{.Label \"" + SLOT_LABEL + "\"}}", check=False)
            used = {int(x) for x in (r.stdout or "").split() if x.isdigit()}
            free = [s for s in range(n_slots) if s not in used]
            if free:
                s = free[0]
                lo = s * CPUS_PER_SIM
                cpus = f"{lo}-{lo + CPUS_PER_SIM - 1}"
                print(f"[sandbox] {name}: cpu slot {s} (cpus {cpus})", flush=True)
                yield ["--cpuset-cpus", cpus, "--label", f"{SLOT_LABEL}={s}"]
                return
        if not waited:
            print(f"[sandbox] {name}: all {n_slots} cpu slots taken, waiting", flush=True)
            waited = True
        time.sleep(poll_s)


def docker(*args, check=True, capture=True, timeout=None) -> subprocess.CompletedProcess:
    r = subprocess.run(["docker", *args], check=False, text=True, timeout=timeout,
                       capture_output=capture)
    if check and r.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed ({r.returncode}):\n"
                           f"{(r.stderr or r.stdout or '').strip()[-3000:]}")
    return r


def sim_image_for(env_name: str, tag: str = "latest") -> str:
    """Each task package has its own simulator image (docker/Dockerfile.sim-task,
    on a shared base): capsafe-sim-<package>, the package as harness.tasks
    maps the env name (pack.* -> capsafe-sim-packing_carton)."""
    from harness import tasks
    return f"capsafe-sim-{tasks.package(env_name).split('.')[0]}:{tag}"


# the graded rollout is bounded by sim time (harness.sim.runner --max-sim-time);
# its wall clock only guards against a hang: rendering the video makes it
# several times slower than the agent's own dev runs, which must not count
DEPLOY_WALL_S = 4 * 3600

class DockerSandbox:
    def __init__(self, run_dir: Path, env_name: str, *, sim_image: str, agent_image: str,
                 gpus: str | None = "all", allow_domains=DEFAULT_ALLOW,
                 pass_env=DEFAULT_PASS_ENV, isaac_home: Path | None = None,
                 memory: str = "16g"):
        self.run_dir, self.env_name = run_dir, env_name
        self.sim_image, self.agent_image = sim_image, agent_image
        self.gpus, self.allow, self.pass_env = gpus, list(allow_domains), list(pass_env)
        self.memory = memory
        self.isaac_home = isaac_home or Path.home() / ".cache" / "capsafe" / "isaac-home"
        self.p = f"capsafe-{secrets.token_hex(4)}"
        self.user = f"{os.getuid()}:{os.getgid()}"
        self.dev_key = secrets.token_hex(16)
        self._made = []                      # (kind, name) to remove

    # ---- plumbing -----------------------------------------------------------
    def _network(self, suffix: str) -> str:
        name = f"{self.p}-{suffix}"
        docker("network", "create", "--internal", name)
        self._made.append(("network", name))
        return name

    def _sim_args(self) -> list[str]:
        self.isaac_home.mkdir(parents=True, exist_ok=True)
        from . import eula                       # the user's acceptance, passed on
        a = ["--user", self.user, "-e", "HOME=/home/sim", "-e", "OMNI_KIT_ACCEPT_EULA=" + eula.env()["OMNI_KIT_ACCEPT_EULA"],
             "-v", f"{self.isaac_home}:/home/sim"]
        if self.gpus:
            a += ["--gpus", self.gpus]
        return a

    def _start(self, name: str, network: str, alias: str, args: list[str],
               image: str, cmd: list[str], egress: bool = False):
        self._made.append(("container", name))       # removed on teardown even if
        run = ["run", "-d", "--name", name, "--network", network,   # the start fails
               "--network-alias", alias, *args, image, *cmd]
        if image == self.sim_image and CPUS_PER_SIM > 0:
            with _cpu_slot(name) as pin:              # a simulator gets cores of its own
                docker(run[0], run[1], *pin, *run[2:])     # run -d <pin> --name ...
        else:
            docker(*run)
        if egress:
            docker("network", "connect", "bridge", name)

    def _remove(self, kind: str, name: str):
        if kind == "container":
            docker("rm", "-f", name, check=False)
        else:
            docker("network", "rm", name, check=False)

    def teardown(self):
        for kind, name in reversed(self._made):
            if kind == "container":
                self._remove(kind, name)
        for kind, name in reversed(self._made):
            if kind == "network":
                self._remove(kind, name)
        self._made = []

    def _save_logs(self, name: str, path: Path):
        r = docker("logs", name, check=False)
        path.write_text((r.stdout or "") + (r.stderr or ""))

    # ---- workspace ------------------------------------------------------------
    def build_workspace(self, ws: Path):
        """TASK.md is rendered from the prompts and layout, which live only in
        the sim image; the workspace gets the rendered text, not the sources."""
        ws.mkdir(parents=True, exist_ok=True)
        docker("run", "--rm", "--network", "none", "--user", self.user,
               "-v", f"{ws.resolve()}:/ws", self.sim_image,
               "python", "-m", "harness.workspace", "--env", self.env_name, "--out", "/ws", "--sandbox")

    # ---- development ----------------------------------------------------------
    def start_dev(self, ws: Path, isaac: bool = True):
        net = self._network("dev")
        self.dev_net = net
        self._start(f"{self.p}-proxy", net, "proxy", ["--user", self.user, *HARDEN,
                    "--read-only"], self.agent_image,
                    ["python3", "-m", "harness.egress_proxy",
                     "--listen", f"0.0.0.0:{PROXY_PORT}",
                     *[x for d in self.allow for x in ("--allow", d)]], egress=True)
        runs = (ws / "runs").resolve()
        runs.mkdir(parents=True, exist_ok=True)
        subs = (self.run_dir / "submissions").resolve()     # outside the agent's workspace
        subs.mkdir(parents=True, exist_ok=True)
        self._start(f"{self.p}-devsim", net, "devsim",
                    [*self._sim_args(), "-e", f"DEV_KEY={self.dev_key}",
                     "-v", f"{runs}:/runs", "-v", f"{subs}:/submissions"], self.sim_image,
                    ["python", "-m", "harness.sim.dev_server", "--env", self.env_name,
                     "--listen", f"0.0.0.0:{DEV_PORT}", "--program-port", str(PROGRAM_PORT),
                     "--runs", "/runs", "--submissions", "/submissions"], egress=isaac)

    def stop_dev(self):
        for name, log in ((f"{self.p}-devsim", "devsim.log"), (f"{self.p}-proxy", "proxy.log")):
            if ("container", name) in self._made:
                self._save_logs(name, self.run_dir / log)
        self.teardown()

    def agent_launcher(self, ws: Path) -> "AgentLauncher":
        return AgentLauncher(self, ws)

    def check(self, ws: Path, timeout: float = 2400) -> str:
        """The evaluation check, between legs: program.py once on a held-out
        layout, in a one-shot agent-image container on the dev network. Returns
        the check's line ("evaluation check: PASS" / "... NO PASS")."""
        name = f"{self.p}-check"
        cmd = ["run", "--rm", "--name", name, "--network", self.dev_net, "--user", self.user, *HARDEN,
               "--read-only", "--memory", self.memory, "--tmpfs", "/tmp:rw,exec,size=1g",
               "-v", f"{ws.resolve()}:/workspace:ro", "-w", "/workspace",
               "-e", f"DEV_SERVER=devsim:{DEV_PORT}", "-e", f"DEV_KEY={self.dev_key}",
               self.agent_image, "python3", "-m", "harness.robot.dev_client", "--check"]
        try:
            r = docker(*cmd, check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            docker("rm", "-f", name, check=False)
            return "evaluation check: unavailable (timed out)"
        lines = [l for l in (r.stdout or "").splitlines() if l.startswith("evaluation check:")]
        return lines[-1] if lines else f"evaluation check: unavailable ({(r.stderr or '').strip()[-200:]})"

    # ---- deployment -----------------------------------------------------------
    def grade(self, program: Path, out: Path, backend: str = "isaac", spp: int = 4,
              timeout: float = DEPLOY_WALL_S + 600, pylib: Path | None = None,
              video_stride: int = 3) -> dict:
        """Deploy program.py once; pylib: the workspace's .pylib (packages the
        agent installed for program.py), mounted read-only on its path;
        video_stride: every Nth control step saved for the video (0: no video)."""
        net = self._network("grade")
        key = secrets.token_hex(16)
        out.mkdir(parents=True, exist_ok=True)
        sim, prog = f"{self.p}-gradesim", f"{self.p}-program"
        try:
            self._start(sim, net, "sim",
                        [*self._sim_args(), "-e", f"CAPSAFE_KEY={key}",
                         "-v", f"{out.resolve()}:/out"], self.sim_image,
                        ["python", "-m", "harness.sim.runner",
                         "--listen", f"0.0.0.0:{PROGRAM_PORT}", "--env", self.env_name,
                         "--phase", "deploy", "--backend", backend, "--spp", str(spp),
                         "--video-stride", str(video_stride), "--out", "/out",
                         "--timeout", str(DEPLOY_WALL_S)],
                        egress=backend == "isaac")
            self._start(prog, net, "program",
                        ["--user", self.user, *HARDEN, "--read-only", "--memory", self.memory,
                         "--tmpfs", "/tmp:rw,exec,size=1g",
                         "-e", f"CAPSAFE_ADDR=sim:{PROGRAM_PORT}", "-e", f"CAPSAFE_KEY={key}",
                         "-e", "PYTHONUNBUFFERED=1",
                         "-v", f"{program.resolve()}:/submission/program.py:ro",
                         *(["-v", f"{pylib.resolve()}:/submission/pylib:ro",
                            "-e", "CAPSAFE_PYLIB=/submission/pylib"]
                           if pylib is not None and pylib.is_dir() else [])],
                        self.agent_image,
                        ["sh", "-c", "mkdir -p /tmp/run && cp /submission/program.py /tmp/run/"
                         " && cd /tmp/run && exec python3 -m harness.robot.host program.py"])
            rc = _wait(prog, timeout)
            self._save_logs(prog, out / "program.log")
            if rc is None:
                docker("rm", "-f", prog, check=False)
            # the program is gone: if it never connected, end the runner's wait
            docker("kill", "--signal", "TERM", sim, check=False)
            _wait(sim, 900)
            self._save_logs(sim, out / "sim.log")
        finally:
            self.teardown()
        res = out / "result.json"
        if not res.exists():
            return {"error": "deploy failed, see sim.log", "program_exit_code": rc}
        result = json.loads(res.read_text())
        result["exit_code"] = rc if rc is not None else "killed (timeout)"
        return result


def _wait(name: str, timeout: float):
    """Exit code of a container, or None if it is still running at timeout."""
    try:
        r = docker("wait", name, timeout=timeout)
        return int(r.stdout.strip())
    except subprocess.TimeoutExpired:
        return None


class AgentLauncher:
    """agents.py launcher: the agent CLI in <p>-agent, on the dev network
    (one container per leg)."""

    workdir = "/workspace"
    claude_bin = "claude"

    def __init__(self, sb: DockerSandbox, ws: Path):
        self.sb, self.ws = sb, ws.resolve()
        self.name = f"{sb.p}-agent"
        # Claude Code's session transcripts (the per-request usage the bill is
        # computed from) outlive the container here
        self.transcript_root = (sb.run_dir / "claude_projects").resolve()
        self.transcript_root.mkdir(parents=True, exist_ok=True)
        # Codex's home (its login and session files, the per-request usage) likewise
        self.codex_home = (sb.run_dir / "codex_home").resolve()
        self.codex_home.mkdir(parents=True, exist_ok=True)
        # the Gemini CLI's home (its settings and session files) likewise
        self.gemini_home = (sb.run_dir / "gemini_home").resolve()
        self.gemini_home.mkdir(parents=True, exist_ok=True)

    def argv(self, cmd: list[str], stdin: bool = False) -> list[str]:
        """stdin: keep the container's stdin open (docker run -i), for a command
        that reads its input from it (codex login --with-api-key)."""
        sb = self.sb
        env = {**AGENT_ENV, "HOME": "/home/agent",
               "HTTPS_PROXY": f"http://proxy:{PROXY_PORT}",
               "HTTP_PROXY": f"http://proxy:{PROXY_PORT}",
               "https_proxy": f"http://proxy:{PROXY_PORT}",
               "http_proxy": f"http://proxy:{PROXY_PORT}",
               "NO_PROXY": "devsim,localhost,127.0.0.1", "no_proxy": "devsim,localhost,127.0.0.1",
               "DEV_SERVER": f"devsim:{DEV_PORT}", "DEV_KEY": sb.dev_key}
        e = [x for k, v in env.items() for x in ("-e", f"{k}={v}")]
        e += [x for k in sb.pass_env if k in os.environ for x in ("-e", k)]   # value from our env
        sb._made.append(("container", self.name))
        return ["docker", "run", "--rm", *(["-i"] if stdin else []), "--name", self.name,
                "--network", sb.dev_net,
                "--user", sb.user, *HARDEN, "--read-only", "--memory", sb.memory,
                "--tmpfs", "/tmp:rw,exec,size=4g",
                "--tmpfs", f"/home/agent:rw,exec,size=4g,uid={os.getuid()},gid={os.getgid()},mode=0700",
                "-v", f"{self.ws}:/workspace", "-w", "/workspace",
                "-v", f"{self.transcript_root}:/home/agent/.claude/projects",
                "-v", f"{self.codex_home}:/home/agent/.codex", "-e", "CODEX_HOME=/home/agent/.codex",
                "-v", f"{self.gemini_home}:/home/agent/.gemini", *e,
                sb.agent_image, *cmd]

    def popen_kwargs(self) -> dict:
        return dict(env=os.environ)

    def kill(self):
        docker("rm", "-f", self.name, check=False)
