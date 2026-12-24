"""The b10 circuit: two AdEx cell types, their synapses and the network sizes.

The numbers are those of the paper's reference network (Methods, "Network and reference
simulations"): 8,000 regular-spiking (RS) excitatory and 2,000 fast-spiking (FS) inhibitory
adaptive exponential integrate-and-fire neurons (Brette and Gerstner, 2005), directed Bernoulli
connectivity p = 0.05, conductance-based exponential synapses, and RS spike-triggered
adaptation b_E = 10 pA ("b10"). Everything here is in SI units.
These are default parameters, we did not optimize/tune them for any particular purpose.
Our goal is to provide a simple, reproducible and realistic network for testing mean-field models,
therefore we simply used the fedault network of (Sacha et al., 2025).

The physiological-transfer study changes exactly one value at a time (``b_E``, ``tau_e`` or
``tau_i``); :func:`b10` takes those three as arguments and leaves every other value fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

PA = 1e-12  # one picoampere in amperes


@dataclass(frozen=True)
class Cell:
    """One conductance-based AdEx cell type (SI units: F, S, V, s, A).

    ``C dV/dt = gL (EL - V) + gL Delta exp((V - VT) / Delta) + g_e (E_e - V) + g_i (E_i - V) - w``
    with a spike when ``V`` crosses ``Vcut``, a reset to ``Vr``, ``w += b`` and a refractory
    period. Each incoming excitatory (inhibitory) event adds ``Q_e`` (``Q_i``) to the
    conductance, which then decays with ``tau_e`` (``tau_i``).
    """

    name: str
    C: float
    gL: float
    EL: float
    Delta: float
    VT: float
    Vcut: float
    Vr: float
    tau_w: float
    a: float
    b: float
    refractory: float
    v_init: float
    tau_e: float
    E_e: float
    Q_e: float
    tau_i: float
    E_i: float
    Q_i: float


@dataclass(frozen=True)
class Circuit:
    """The network: cell types, sizes and the expected number of afferents of each kind."""

    RS: Cell
    FS: Cell
    n_exc: int = 8000
    n_inh: int = 2000
    p: float = 0.05
    #: expected afferents of one neuron, K = N p (also the external pool sizes times p)
    k_e: int = 400
    k_i: int = 100

    def cell(self, cell_type: str) -> Cell:
        return self.RS if cell_type == "RS" else self.FS

    @property
    def b_e(self) -> float:
        """RS spike-triggered adaptation increment (A)."""
        return self.RS.b

    @property
    def tau_w(self) -> float:
        """RS adaptation time constant (s)."""
        return self.RS.tau_w


def b10(b_e_pA: float = 10.0, tau_e_ms: float = 5.0, tau_i_ms: float = 5.0) -> Circuit:
    """Return the b10 circuit, optionally with one changed physiological value.

    ``b_e_pA`` is the RS adaptation increment, ``tau_e_ms`` and ``tau_i_ms`` the synaptic
    decay times of every excitatory and inhibitory pathway (recurrent and external). The
    synaptic peaks ``Q_e = 1.5 nS`` and ``Q_i = 5 nS`` stay fixed, so the integrated
    conductance of one event, ``Q tau``, changes with the decay.
    """
    # Values are written in the units of the paper and converted by one multiplication, as in
    # the reference configuration. (1.5 * 1e-9 and the literal 1.5e-9 differ in the last bit;
    # keeping the same arithmetic lets the forecasts here equal the retained ones exactly.)
    mV, ms, pF, nS, pA = 1e-3, 1e-3, 1e-12, 1e-9, PA
    common = dict(
        C=200 * pF, gL=10 * nS, EL=-65 * mV, VT=-50 * mV, Vr=-65 * mV, a=0 * nS,
        refractory=5 * ms, v_init=-60 * mV,
        tau_e=float(tau_e_ms) * ms, E_e=0 * mV, Q_e=1.5 * nS,
        tau_i=float(tau_i_ms) * ms, E_i=-80 * mV, Q_i=5 * nS,
    )  # fmt: skip
    rs = Cell(
        name="RS", Delta=2 * mV, Vcut=-40 * mV, tau_w=500 * ms, b=float(b_e_pA) * pA, **common
    )
    # FS: no adaptation; the stored tau_w is only a placeholder of the circuit record
    fs = Cell(name="FS", Delta=0.5 * mV, Vcut=-47.5 * mV, tau_w=1e9 * ms, b=0 * pA, **common)
    return Circuit(RS=rs, FS=fs)


#: The 14 settings of the physiological-transfer study: name -> the arguments of :func:`b10`.
#: Exactly one value differs from nominal in each (b_E in pA, decays in ms).
TRANSFER_CONDITIONS: dict[str, dict[str, float]] = {
    "nominal": {},
    "bE0": {"b_e_pA": 0.0},
    "bE5": {"b_e_pA": 5.0},
    "bE20": {"b_e_pA": 20.0},
    "bE30": {"b_e_pA": 30.0},
    "bE100": {"b_e_pA": 100.0},
    "tauE4p0": {"tau_e_ms": 4.0},
    "tauE4p5": {"tau_e_ms": 4.5},
    "tauE5p5": {"tau_e_ms": 5.5},
    "tauE6p0": {"tau_e_ms": 6.0},
    "tauI4p0": {"tau_i_ms": 4.0},
    "tauI4p5": {"tau_i_ms": 4.5},
    "tauI5p5": {"tau_i_ms": 5.5},
    "tauI6p0": {"tau_i_ms": 6.0},
}


def condition(name: str) -> Circuit:
    """Return the circuit of one transfer condition (for example ``"tauE6p0"``)."""
    return b10(**TRANSFER_CONDITIONS[name])


def with_cells(circuit: Circuit, **changes: float) -> Circuit:
    """Return ``circuit`` with the same field changed on both cell types (for example ``Q_e``)."""
    return replace(circuit, RS=replace(circuit.RS, **changes), FS=replace(circuit.FS, **changes))
