"""The program side: what runs in the agent's container (/opt/capsafe/harness/robot).

    wire.py        length-prefixed JSON over a socket (no pickle)
    api.py         Robot: the object an agent's program gets
    host.py        runs program.py: main(robot) or solve(robot)
    dev_client.py  ./dev_run, ./submit and the harness's evaluation check

Standalone on purpose (stdlib + numpy): nothing of the benchmark is imported here.
"""
