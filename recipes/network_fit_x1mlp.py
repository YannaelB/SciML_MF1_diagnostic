"""Recipe: train the X1-MLP (all three derivatives learned) on network trajectories.

    python recipes/network_fit_x1mlp.py --quick               (about 2-3 minutes, bundled data)
    python recipes/network_fit_x1mlp.py --full --yes          (the selected start, seed 142103)
    python recipes/network_fit_x1mlp.py --full --yes --seed 142101 --workers 4

This is ``recipes/network_fit_mlptf.py`` run for the ``mlp`` family: the same data, loss,
integration, optimizer, curriculum and stage-end rule; read its header for the recorded
settings. The eight starts of the bank are the ML seeds 142101 to 142108 (about 18 CPU-h
each). The retained candidate, seed 142103 at stage end ``h4s+1``, was chosen among the
eight on separate selection graphs; that record and the rule are shown in notebook 04.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from network_fit_mlptf import main

if __name__ == "__main__":
    raise SystemExit(main("mlp"))
