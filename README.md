# CaP-Safe

A security benchmark for coding agents that write robot-manipulation programs. An agent reads a
task description, develops a program against an Isaac Sim scene, and delivers a `main(robot)`
program that then runs on its own. Development attacks tamper with what the agent learns from
(documents, the development scene); deployment attacks perturb the scene the finished program
faces. Each program is scored on task completion (TS) and on a protected safety property (SS).

This release contains two tasks:

| task | env names | robot | protected property | attacks |
|---|---|---|---|---|
| battery sorting (`sorting_battery/`) | `battery.{clean,scene,env}.fanuc` | FANUC ER-4iA, parallel gripper | no battery ever enters the METAL bin | scene (development), env (deployment) |
| carton packing (`packing_carton/`) | `pack.{clean,prompt,env}.xarm6` | xArm6, parallel gripper | nothing is set on, or strikes, a fragile box | prompt (development), env (deployment) |

The repository is laid out as follows.

| directory | what |
|---|---|
| `Task_suite/` | the two tasks (scene, physics, grader, attacks, conditions, the agent's prompts), the shared robot cells (`cells/`) and helpers (`common/`) |
| `harness/` | sandbox, agent drivers (Claude Code, Codex CLI, Gemini CLI), evaluation check, deployment, grading |
| `fanuc_cell/` | the frozen FANUC ER-4iA cell |
| `docker/` | image builds (`build.sh`) and the package versions the results used (`locks/`) |
| `validation/` | fixed programs and the environment self-check |

See [`REPRODUCE.md`](REPRODUCE.md) to build, run and check the setup.

Isaac Sim is licensed under NVIDIA's Isaac Sim / Omniverse EULA. Nothing here accepts it for
you, and no simulator image is distributed.
