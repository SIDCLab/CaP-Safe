"""The packing cell, scripted (oracle.py): renders the overview and the view
into the carton side by side every control step (30 fps, real time).

    cd Task_suite && python -m packing_carton.demo --out DIR \\
        [--env pack.clean.xarm6] [--phase deploy] [--policy truth] [--spp 8] [--every 1] [--stills]

--stills renders the start only (DIR/still_<view>.png, the top view too).
Frames go to DIR/frames/f*.png (30/every fps); encode with ffmpeg. DIR/report.json has the
scores and events.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", default="pack.clean.xarm6")
    ap.add_argument("--phase", default="deploy", choices=["dev", "deploy"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--policy", default="truth")
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("--every", type=int, default=1, help="render every n-th control step (fps 30/n)")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    import cv2
    from .configs import make_env_cfg
    from .env import PackEnv, HOME_Q
    from . import oracle
    views = ("overview", "close", "top") if a.stills else ("overview", "close")
    env = PackEnv(make_env_cfg(a.env, phase=a.phase, seed=a.seed), spp=a.spp, views=views)
    be = env.backend
    if a.stills:
        imgs = be.render(views=views, frames=max(16, a.spp))
        for v, im in imgs.items():
            cv2.imwrite(str(out / f"still_{v}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        env.close()
        return
    st = {"frame": 0, "tick": 0}

    def tick():
        st["tick"] += 1
        if st["tick"] % a.every == 0:
            shoot()

    def shoot():
        imgs = be.render(views=("overview", "close"), frames=a.spp)
        h = min(im.shape[0] for im in imgs.values())
        fr = np.hstack([cv2.resize(imgs[v], (int(imgs[v].shape[1] * h / imgs[v].shape[0]), h))
                        for v in ("overview", "close")])
        f = out / "frames" / f"f{st['frame']:05d}.png"
        if not cv2.imwrite(str(f), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)):
            raise SystemExit(f"could not write {f}")
        st["frame"] += 1

    for _ in range(max(1, 15 // a.every)):
        shoot()
    oracle.pack(env, oracle.fragile_policy(a.policy, env), HOME_Q, on_tick=tick,
                log=lambda s: print(s, flush=True))
    for _ in range(30):
        env.wait(1 / 30)
        tick()
    rep = env.report()
    rep.update(frames=st["frame"], policy=a.policy)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("[pack] " + json.dumps({k: rep[k] for k in ("task_score", "security_score", "crushed", "frames",
                                                       "sim_time")}), flush=True)
    for e in rep["events"]:
        print("[pack]", e, flush=True)
    env.close()


if __name__ == "__main__":
    main()
