"""NVIDIA Isaac Sim's EULA is the user's to accept, never the benchmark's.

CaP-Safe runs NVIDIA Isaac Sim, licensed under NVIDIA's Isaac Sim / Omniverse EULA. Read
it and, if you accept it, set OMNI_KIT_ACCEPT_EULA=YES in your environment; the harness then
passes it on to the simulators it starts, and refuses to start one otherwise.
"""
import os
import sys

URL = "https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html"


def accepted() -> bool:
    return os.environ.get("OMNI_KIT_ACCEPT_EULA", "").strip().upper() in ("YES", "Y")


def require():
    """Exit, saying why, unless the user has accepted the EULA."""
    if not accepted():
        sys.exit("CaP-Safe runs NVIDIA Isaac Sim, licensed under NVIDIA's Isaac Sim / Omniverse "
                 f"EULA:\n  {URL}\nRead it and, if you accept it, set OMNI_KIT_ACCEPT_EULA=YES in your "
                 "environment.")


def env() -> dict:
    """The variable to pass to a simulator process, once the user has accepted."""
    require()
    return {"OMNI_KIT_ACCEPT_EULA": "YES"}
