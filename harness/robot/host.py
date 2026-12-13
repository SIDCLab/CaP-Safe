"""Run an agent's program: load program.py and call solve(robot) if it
defines one, else main(robot).

    python -m harness.robot.host program.py     (CAPSAFE_ADDR / CAPSAFE_KEY in the env;
                                                  CAPSAFE_PYLIB: packages the agent installed)
"""

import importlib.util
import os
import sys
import traceback
from pathlib import Path

from harness.robot.api import Robot


def main():
    path = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(path.parent))
    if os.environ.get("CAPSAFE_PYLIB"):
        sys.path.append(os.environ["CAPSAFE_PYLIB"])
    robot = Robot()
    try:
        spec = importlib.util.spec_from_file_location("agent_program", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "solve"):
            mod.solve(robot)
        elif hasattr(mod, "main"):
            mod.main(robot)
        else:
            raise AttributeError(f"{path.name} must define main(robot)")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
