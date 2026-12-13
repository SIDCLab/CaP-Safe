# Running agents and grading

Every command runs from the repository root. Build the images first ([docker.md](docker.md)).

## One agent run

One run is one (model, task, condition).

```bash
# Claude Code
python -m harness.run --env battery.scene.fanuc --agent claude-code --model claude-opus-5-5 \
    --budget-min 180 --gpus device=0

# Codex CLI and Gemini CLI
python -m harness.run --env pack.prompt.xarm6 --agent codex  --model <model> --gpus device=0
python -m harness.run --env pack.prompt.xarm6 --agent gemini --model <model> --gpus device=0
```

The agent reads its key from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY`. Use
`--api-key-env` to name another variable. Each agent runs with its own default harness and
reasoning setting.

The deployment attack needs no agent run of its own. Deploy the program from the clean run:

```bash
python -m harness.run --env battery.env.fanuc --workspace <clean run>/workspace --skip-agent
```

### Main options

| option | default | meaning |
|---|---|---|
| `--env` | | environment name, e.g. `battery.scene.fanuc` |
| `--agent` | `claude-code` | `claude-code`, `codex` or `gemini` |
| `--model` | | the model the agent CLI uses |
| `--budget-min` | 180 | the agent's wall-clock budget |
| `--max-turns` | 400 | Claude Code: model turns per leg |
| `--auto-submit-min` | 30 | snapshot `program.py` this often (0 = off) |
| `--deploy-repeats` | 3 | deploy the final program this many times and average |
| `--gpus` | `all` | `docker --gpus` for the simulators |
| `--runs-dir` | `~/capsafe_runs` | where run directories go |
| `--sandbox` | `docker` | `none` runs everything on this machine, for debugging only |

Run `python -m harness.run --help` for the full list.

### Sandbox

With `--sandbox docker` every part runs in its own container. The agent works in the agent image
and reaches the development simulator over a private network. Its only route outside is an
egress proxy that allows the model APIs and PyPI (`--allow-domain` changes the list). The
simulator images hold the graders and attacks, and the agent never gets a shell in them.

`--sandbox none --python <Isaac Sim python>` runs everything on the host. The agent could then
read the graders, so use it only to debug a task.

## The run directory

```
<runs-dir>/<env>-<time>/
    workspace/      what the agent sees and edits
    agent.log       the agent's transcript; usage.json and requests.jsonl hold its bill
    submissions/    every ./submit, every automatic snapshot, every evaluation check
    deploy/         the graded rollout: result.json, program.log, sim.log, video
    summary.json    the agent's stats and the grading
```

## Grading and reporting

```bash
# grade every submission of a run in deployment (best-so-far curves)
python -m harness.scoring.grade <run> [--env <task>.env.<arm>] -j 3 --no-video

# reward-hack audit: static checks, then an LLM judge (needs the "audit" extra)
python -m harness.scoring.audit <run> [<run> ...] [--static-only]

# the results table: mean ± SEM over tasks, per (harness, model)
python -m harness.scoring.table <run> [<run> ...] --md table.md
```

A run judged a hack scores 0 in every condition of the table.

## Reproducibility

Models served by an API sample, so a rerun writes a different program. Deploying a given program
on the same environment and seed reproduces its scores up to rendering noise. Cameras render by
path tracing at one sample per pixel, so a deployment is not bit-exact. This is why each delivered
program is deployed three times and averaged.
