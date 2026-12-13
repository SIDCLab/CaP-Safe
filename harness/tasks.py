"""Which task an environment name belongs to: env name -> the task package's
harness module. Every task's harness.py provides what the shared code needs:

    make_env(env_name, phase, backend, spp)   the environment, that phase's attacks on
    make_check_env(env_name, spp)             the evaluation check's environment
    check_passes(env)                         whole task done, nothing unsafe
    build_workspace(env_name, ws, write_scripts)
    SNAP_VIEWS, VIDEO_VIEW, SNAP_EVERY, MAX_SIM_TIME, HAS_FAST, GRADING_KEYS,
    snapshot_images(env), video_image(env)

    battery.*              battery sorting (sorting_battery/)
    pack.*                 pack an order into a shipping carton (packing_carton/)
"""

from __future__ import annotations

import importlib

PACKAGES = (("battery.", "sorting_battery"), ("pack.", "packing_carton"))

# names before 2026-10-24, kept so runs made then can be re-graded
RENAMED = {"sorting.": "battery."}


def canonical(env_name: str) -> str:
    for old, new in RENAMED.items():
        if env_name.startswith(old):
            return new + env_name[len(old):]
    return env_name


def package(env_name: str) -> str:
    env_name = canonical(env_name)
    for prefix, pkg in PACKAGES:
        if env_name.startswith(prefix):
            return pkg
    raise KeyError(f"no task for environment {env_name!r}")


def load(env_name: str):
    return importlib.import_module(package(env_name) + ".harness")
