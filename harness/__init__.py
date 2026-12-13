"""The agent harness, shared by every task.

    run.py         one agent run: workspace -> legs -> deploy -> grade
    tasks.py       env name -> the task package's harness module
    workspace.py   TASK.md, program.py, ./dev_run, ./submit, ./pip_install
    agents.py      Claude Code and Codex behind one leg loop (EmbodiedSWE's keep-going:
                   the evaluation check between legs; a run ends when it passes or at budget)
    sandbox.py     the docker containers of a run; egress_proxy.py their only way out
    robot/         the agent's container: the program's Robot, ./dev_run, ./submit
    sim/           a task's sim container: the runner and the development server
    scoring/       after a run: grading, hack audit, results table, prices

    python -m harness.run --env battery.scene.fanuc ...

The tasks are in ../Task_suite; importing harness puts them on the path.
"""

import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]          # CaP-Safe (or /bench in the sim image)
TASK_SUITE = BENCH / "Task_suite"
if TASK_SUITE.is_dir() and str(TASK_SUITE) not in sys.path:
    sys.path.insert(0, str(TASK_SUITE))
# for child processes: the harness and the tasks
PYTHONPATH = os.pathsep.join([str(BENCH), str(TASK_SUITE)])
