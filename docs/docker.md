# Docker images

## Building

```bash
OMNI_KIT_ACCEPT_EULA=YES ./docker/build.sh
```

This builds four images.

| image | contents |
|---|---|
| `capsafe-agent` | Claude Code, Codex CLI, Gemini CLI and the egress proxy |
| `capsafe-sim-base` | Ubuntu 24.04, Isaac Sim 6.0.1.0, the robot cells and the harness |
| `capsafe-sim-sorting_battery` | the base plus the battery task |
| `capsafe-sim-packing_carton` | the base plus the packing task |

Each task image holds only its own task. To rebuild one task image:

```bash
TASKS=packing_carton OMNI_KIT_ACCEPT_EULA=YES ./docker/build.sh
```

The images need about 30 GB of disk. The three simulator images share the Isaac Sim layers.

## Isaac Sim EULA

The simulator images install NVIDIA Isaac Sim, which is licensed under NVIDIA's Isaac Sim /
Omniverse EULA. Read the EULA. If you accept it, set `OMNI_KIT_ACCEPT_EULA=YES`. `build.sh`,
`harness.run` and the grader refuse to start otherwise (`harness/eula.py`). No simulator image is
distributed.

## Pinned versions

- The base images are pinned by digest.
- pip installs are constrained to the versions in `docker/locks/*.pip.txt`.
- `docker/locks/*.apt.txt` records the Debian packages of the images the results ran on.
  These are not enforced at build time.
- `docker/locks/images.txt` records the image IDs on the benchmark machine.

The robot USDs (xArm6, ER-4iA) are fetched from NVIDIA's Isaac Sim 6.0 asset server at run time,
so the simulators need network access to it.

## Hardware

The results were produced on 2 × NVIDIA L40S with 24 vCPU. Rendering is sensitive to CPU load,
so each simulator is pinned to its own cores (`CAPSAFE_CPUS_PER_SIM`).
