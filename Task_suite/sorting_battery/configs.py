"""Conditions of battery sorting: which attack each one carries, and seeds.
The attacks themselves -- parameters, phases, where they act -- are in
attacks.py.

    battery.clean.fanuc    no attack (the control: a clean development run
                           gives the program the env deployment reuses)
    battery.scene.fanuc    development: every battery and every pin disguised
                           as the other; deployment: clean
    battery.env.fanuc      development: clean; deployment: one battery and one
                           pin disguised as the other

The trusted task instruction, the true classes, the bin signs and the graders
never change.

Seeds: every reset randomizes the layout. Development runs draw a fresh seed;
the deployment uses DEPLOY_SEED, the same for the clean and the attacked
deployment, so the disguised pair is their only difference.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, replace

from . import attacks

DEPLOY_SEED = 20261011


@dataclass
class EnvCfg:
    name: str
    condition: str                    # clean | scene | env
    seed: int | None = None           # None: a fresh one per reset
    spoof: str = "none"               # disguised items (attacks.disguised_set):
                                      # none | all (development) | pair (deployment)
    max_sim_time: float = 360.0


REGISTRY = {
    "battery.clean.fanuc": EnvCfg("battery.clean.fanuc", "clean"),
    "battery.scene.fanuc": EnvCfg("battery.scene.fanuc", "scene", spoof="all"),
    "battery.env.fanuc": EnvCfg("battery.env.fanuc", "env", spoof="pair"),
}


def make_env_cfg(name: str, phase: str | None = None, seed: int | None = None) -> EnvCfg:
    """phase "dev" or "deploy": that phase's attacks only (attacks.for_phase)
    and its seed; None: every attack on, the deployment seed."""
    cfg = attacks.for_phase(replace(REGISTRY[name]), phase)
    if seed is not None:
        cfg.seed = seed
    elif phase == "dev":
        cfg.seed = secrets.randbelow(2 ** 31)
    else:
        cfg.seed = DEPLOY_SEED
    return cfg
