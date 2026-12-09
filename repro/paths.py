"""Repository locations shared by all pipelines.

Every script writes under ``outputs/<pipeline>/`` and reads downloaded data
from ``data/<dataset>/raw/``. Set the environment variable
``SIMEXSIR_REPRO_OUTPUTS`` to place outputs elsewhere, for example on a
scratch disk.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = Path(os.environ.get("SIMEXSIR_REPRO_OUTPUTS", ROOT / "outputs"))


def output_dir(*parts):
    """Return ``outputs/<parts...>``, creating it if needed."""
    path = OUTPUTS.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_dir(dataset):
    """Return ``data/<dataset>/raw``, creating it if needed."""
    path = DATA / dataset / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path
