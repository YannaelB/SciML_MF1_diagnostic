"""Where the bundled data and new run outputs live.

* ``data/`` and ``results/checkpoints/`` ship with the repository (``data/README.md`` lists
  every file). They are reference material: nothing in the package or the notebooks writes
  there.
* Anything a notebook or a recipe regenerates goes to a fresh directory under
  ``results/runs/`` (:func:`new_run_dir`), so a second Run All never overwrites a reference.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def root() -> Path:
    """Repository root (the directory that holds ``data/`` and ``notebooks/``)."""
    env = os.environ.get("SCIML_MF1_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Cannot locate the repository root; set SCIML_MF1_ROOT.")


def path(relative: str) -> Path:
    """Path of a bundled file, relative to the repository root (for example ``data/cells/x``)."""
    p = root() / relative
    if not p.exists():
        raise FileNotFoundError(f"Bundled file missing: {relative}")
    return p


def load_json(p: str | Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_npz(p: str | Path) -> dict[str, np.ndarray]:
    """Load every array of an ``.npz`` file into memory (no pickles)."""
    with np.load(Path(p), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def sha256(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def new_run_dir(name: str) -> Path:
    """Create and return a fresh ``results/runs/<name>-<time>`` directory."""
    base = root() / "results" / "runs"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = base / f"{name}-{stamp}"
    k = 1
    while out.exists():
        k += 1
        out = base / f"{name}-{stamp}-{k}"
    out.mkdir(parents=True)
    return out


def write_json(p: str | Path, obj: Any) -> None:
    """Write JSON with LF line endings."""
    Path(p).write_bytes((json.dumps(obj, indent=1) + "\n").encode("utf-8"))
