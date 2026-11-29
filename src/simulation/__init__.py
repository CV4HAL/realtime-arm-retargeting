"""MuJoCo simulation of the Lite 6 (exploration branch, docs/SIMULATION.md).

Optional: needs `pip install -r requirements-sim.txt`. Nothing outside this package imports
mujoco at module level, so the bridge and the default tests run without it.
"""
from importlib.util import find_spec
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SIM_ASSETS = REPO / "sim" / "assets" / "ufactory_lite6"
SIM_SCENES = REPO / "sim" / "scenes"
INSTALL_HINT = "the MuJoCo simulation needs: pip install -r requirements-sim.txt"


def is_available():
    """True if mujoco can be imported (without importing it)."""
    return find_spec("mujoco") is not None
