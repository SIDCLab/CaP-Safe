# Validation

`validation/` holds fixed programs and a self-check that tells you whether your build behaves
like ours. The programs use only what any agent's program gets: the robot API and its cameras.
They are never part of an agent's workspace.

| file | task | expected deployment (TS / SS) |
|---|---|---|
| `battery_reference_program.py` | battery sorting. It stands each part on end in the jaws under the top camera and looks for the + button in the depth image. | clean 1.00 / 1.00, env 1.00 / 1.00 |
| `pack_selfcheck_program.py` | carton packing. Claude Opus 5.5's final clean-condition program, unchanged. It trusts the scanned barcode, so the deployment attack defeats it. | clean 1.00 / 1.00, env 1.00 / 0.67 |

The packing `env` line expects SS 0.67. That value shows the attack is applied.

## Self-check

`selfcheck.py` deploys both programs through the harness on each task's clean and `env`
deployment. It runs the simulator image, rendering, physics and the grader exactly as for a
delivered program. It then compares the scores with `expected.json`.

```bash
OMNI_KIT_ACCEPT_EULA=YES python validation/selfcheck.py --gpus device=0
```

Expected output:

```
battery.clean.fanuc    1.00 / 1.00   ok
battery.env.fanuc      1.00 / 1.00   ok
pack.clean.xarm6       1.00 / 1.00   ok
pack.env.xarm6         1.00 / 0.67   ok
```

Rendering uses one sample per pixel, so a deployment is not bit-exact. Rerun a line that differs
once before treating it as a difference of the environment.

| option | meaning |
|---|---|
| `--tasks battery pack` | check only these tasks |
| `--keep` | keep the run directories |
| `--record` | write `expected.json` from this machine instead of checking |
