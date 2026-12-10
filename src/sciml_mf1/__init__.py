"""Companion code of the first-order SciML paper.

A small, self-contained package: an AdEx cell and network (``adex``, ``network``), the
observation of population rates and adaptation (``observation``), the transfer functions and
their input-statistics extensions (``transfer_functions``, ``input_statistics``), the
first-order mean field and the learned fields (``mf1``, ``learned``), the replay of recorded
arrivals (``replay``) and the fitting recipes (``fit_cells``, ``fit_input_statistics``,
``fit_network``). The notebooks hold the experiment choices, scores, statistics and figures.

Units. Rates are in Hz and the adaptation ``W`` in pA wherever a state ``(nu_E, nu_I, W)`` is
stored or plotted. Inside the transfer functions everything is SI (V, s, S, A).
"""

__version__ = "0.1.0"
