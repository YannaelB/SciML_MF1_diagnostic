"""One colour, line style and label per model, shared by all notebooks.

A model keeps its colour in every figure. Models that share an origin share a hue and differ
by line style (theta_1 and theta_1 + offset; C / G strict and their labelled continuation).
The hues are the colour-blind-safe set of Okabe and Ito; line style and marker carry the
identity a second time, and every multi-series panel has a legend or direct labels.
"""

from __future__ import annotations

from typing import Any

#: key -> (label, colour, line style, marker)
MODELS: dict[str, tuple[str, str, str, str]] = {
    "snn": ("SNN (trial mean)", "#000000", "-", ""),
    "cell": ("cellular quadratic", "#0072B2", "-", "o"),
    "th_nn": ("th_nn (cell-fitted neural threshold)", "#56B4E9", "-", "s"),
    "rate_nn_raw": ("rate_nn_raw (cell-fitted neural rate)", "#CC79A7", "-", "D"),
    "theta1": (r"$\theta_1$ (network-fitted erfc)", "#D55E00", "-", "o"),
    "offset": (r"$\theta_1$ + origin offset", "#D55E00", (0, (4, 2)), "v"),
    "mlptf": ("MF1-MLP-TF", "#E69F00", "-", "^"),
    "x1mlp": ("X1-MLP", "#009E73", "-", "P"),
    "C": ("C (input-law threshold)", "#8E0152", "-", "X"),
    "G": ("G (generalized moments)", "#332288", "-", "*"),
    "J": ("J (joint response)", "#9B30FF", "-", ">"),
    "tvbsim": ("TVBSim pair", "#543005", "-", "x"),
    "refit": (r"local refit of the $\theta_1$ form", "#D55E00", (0, (5, 1.5, 1, 1.5)), "h"),
}
# Checked with a colour-distance script (a maintainer tool, not shared): among the models
# that share a panel every pair is at least 15 apart for normal vision and 8.6 under simulated
# protan, deutan and tritan vision (OKLab x 100). th_nn and MF1-MLP-TF are light against white
# (contrast 2.3), so they are always drawn with a marker or a label as well.
#: line style of a labelled extrapolation (diagnostic continuation past a support exit)
# This part was mostly handle by Claude Code.
EXTRAPOLATION = (0, (2, 1.5))
SNN_BAND = "#BDBDBD"


def label(key: str) -> str:
    return MODELS[key][0]


def color(key: str) -> str:
    return MODELS[key][1]


def line(key: str, **extra: Any) -> dict[str, Any]:
    """Keyword arguments for ``ax.plot`` of one model's curve."""
    name, col, ls, _marker = MODELS[key]
    return {"color": col, "ls": ls, "label": name, "lw": 1.4, **extra}


def marker(key: str, **extra: Any) -> dict[str, Any]:
    """Keyword arguments for ``ax.plot`` of one model's points."""
    name, col, _ls, mk = MODELS[key]
    return {"color": col, "marker": mk, "ls": "none", "label": name, "ms": 5, **extra}


def apply(rc: dict[str, Any] | None = None) -> None:
    """Set the Matplotlib defaults of the companion figures (vector output, readable sizes)."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.4,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "sciml_mf1",
            "pdf.fonttype": 42,
            **(rc or {}),
        }
    )


def save(fig: Any, stem: str) -> list[str]:
    """Save ``results/figures/<stem>.svg`` and ``.pdf``; return the repository-relative paths.

    The files carry no creation date, so an unchanged figure is rewritten with the same bytes.
    """
    from sciml_mf1 import data

    folder = data.root() / "results" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.svg", metadata={"Date": None}, bbox_inches="tight")
    fig.savefig(
        folder / f"{stem}.pdf",
        metadata={"CreationDate": None, "ModDate": None},
        bbox_inches="tight",
    )
    return [f"results/figures/{stem}.svg", f"results/figures/{stem}.pdf"]
