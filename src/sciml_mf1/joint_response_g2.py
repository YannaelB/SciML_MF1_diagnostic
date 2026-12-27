r"""G2, an earlier joint-response candidate, and its fixed-coefficient ablation.

G2 is not J (:mod:`sciml_mf1.joint_response`). It is the candidate of the lab study that
came before J, and it is the model on which the ablation quoted in the paper was run ("Opposing
effects can hide a cell-response error"). This module evaluates it in the open loop, at network
states that were observed, so that the ablation can be recomputed.

- Common to G2 and J is: E-I pairing, slow excitatory rate modulation, renewal inhibition and
averaging over heterogeneous inputs.

- Differences: 
    1. Voltage moment calculations (G2 kept classical mean voltage \mu_0)
    2. Input heterogeneity (G2 use 7x7 grid over the *total* arrivals, with the same
    recurrent fraction at each point; while J uses 9x9 grid over *recurrent* arrivals,
    with the same external input added at every point).
    3. G2 uses the same W mean adaptation at every point.
    4. G2 uses earlier shared map across adaptation strengths, its own dispersion fit and
    thresholds, while J's separately calibrated map, dispersion and thresholds.
G2 is the model used for the fixed-coefficient ablation (at b_E=0 pA). Only J was used for
the reported joint-response forecasts.


**The response.** For one target population at a state :math:`(\nu_E, \nu_I, W)` with external
rates :math:`(u_E, u_I)`:

1. *The input law.* The statistics map of C and G gives the paired fraction ``rho`` and the
   depth ``a_e`` of the slow excitatory modulation (:class:`sciml_mf1.input_statistics.Law`).
   The unpaired recurrent inhibitory arrivals (rate :math:`\lambda_R = \lambda_{rec,i} - c`)
   are regular: a superposition of renewal trains of rate :math:`h\,\nu_I` with gamma intervals
   of shape ``k`` after a dead time :math:`\Delta` (the frozen *renewal predictor*).
2. *Generalized moments.* The mean voltage is the classical one. The variance and the
   zero-frequency power are sums of four parts,

   .. math::

      \sigma_V^2 = \sigma^2_{\rm Poisson} + \sigma^2_{\rm pair} + \sigma^2_{\rm slow}
      + \sigma^2_{\rm regular}, \qquad \tau_V = \frac{S_V(0)}{2\sigma_V^2},

   the first three being those of G (:func:`sciml_mf1.input_statistics.generalized_moments`)
   and the last one the renewal excess :math:`X(\omega)` of the regular inhibition
   (:func:`sciml_mf1.joint_response.renewal_unit_excess`) seen through the inhibitory synapse
   and the membrane,

   .. math::

      \sigma^2_{\rm regular} = (U_i\tau_i)^2\, \frac{1}{\pi}\int_0^\infty
      \frac{X(\omega)}{(1+\omega^2\tau_i^2)(1+\omega^2\tau_m^2)}\, d\omega, \qquad
      S_{\rm regular}(0) = (U_i\tau_i)^2\, \lambda_R\, (CV^2 - 1),

   with :math:`CV^2 = (1 - r\Delta)^2 / k` and :math:`r = h\,\nu_I`. At the states used here
   both are negative: regular inhibition fluctuates less than Poisson inhibition. The pair
   part is negative too (:math:`U_e > 0 > U_i`).
3. *The rate* is the erfc expression with prefactor 1 and a quadratic threshold in the
   normalized moments, fitted on isolated cells driven by such laws (ten coefficients per cell
   type, :data:`RECORD`).
4. *The average over neurons.* The total excitatory and inhibitory arrival intensities of a
   target are two independent Gaussian variables with means :math:`K_s(\nu_s + u_s)` and

   .. math::

      \mathrm{Var}(\lambda_s) = K_s\, \nu_s^2\, (1 - p + CV_s^2), \qquad
      CV_s^2 = a_s\, \nu_E^{\,c_s},

   (:math:`K_s = N_s p` expected recurrent afferents drawn with probability ``p``;
   :math:`CV_s` is the dispersion of the presynaptic rates, a frozen power law of
   :math:`\nu_E`). The recurrent part of a node is the mean recurrent share of its total. The
   rate is averaged over a 7 x 7 Gauss-Hermite grid; the moments are recomputed at every node,
   every node is kept and the adaptation ``W`` is the same at every node.

G2 differs from J in the mean voltage (J corrects it), in the node variance, in the size of the
grid, in the adaptation of the nodes (J gives each node its own) and in its coefficients.

**The five configurations** (:data:`CONFIGURATIONS`). Each one re-evaluates the response with
the *same* coefficients, map, predictor and dispersion law and changes one thing:

* ``full``: the response above.
* ``averaging off``: one node at the mean input (zero spread between neurons); the law keeps
  its pairs, its slow modulation and its regular inhibition.
* ``pairing off``: the pair part is removed from the variance and from :math:`S_V(0)`. The law
  itself is unchanged, so the unpaired remainders (``lambda_rec - c``) are those of ``full``.
* ``regularity off``: the unpaired inhibitory arrivals are Poisson (no renewal part).
* ``independent``: independent Poisson arrivals with the same mean rates at every node (no
  pairs, no slow modulation, no regular inhibition): the classical moments, averaged.

The *contribution* of a mechanism is ``full`` minus the configuration without it. These are
individual ablations at fixed coefficients. The response is nonlinear, so their effects need
not add up and the split is not a unique decomposition of the response.

**Support.** Nothing is clipped or renormalized. Each evaluation records the quadrature mass
whose node lies outside the calibrated cell conditions (the rule of C and G with one more
coordinate, the inhibitory regularity ``reg_i``) or outside the calibrated moments, and raises
the support flags of C and G when a mass exceeds 0.01, or when the state is outside the training
range of the map, of the predictor or of the dispersion law. A flag marks an extrapolation; the
value is still returned. With ``independent`` and ``regularity off`` the coordinates are those
of the law actually evaluated.

Sources: the G2 record, its supports, the renewal predictor and the dispersion law are those of
the lab study ``joint_response_calibration_v1`` (decision record ADR0026); the ablation is the
factorial stage of ``fs_response_input_law_v1`` (ADR0027).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from sciml_mf1 import data
from sciml_mf1 import input_statistics as ins
from sciml_mf1 import transfer_functions as tf
from sciml_mf1.circuit import PA, Cell, Circuit, b10
from sciml_mf1.joint_response import hermite_nodes, renewal_unit_excess

RECORD = "data/recurrent_inputs/g2_ablation_record.json"
RENEWAL_NODES = 1024  # Gauss-Legendre nodes of the renewal integral


@dataclass(frozen=True)
class Configuration:
    """One fixed-coefficient evaluation of G2: what the evaluation keeps.

    ``retained`` is the name of the same configuration in the lab study.
    """

    retained: str
    averaging: bool = True  # average over the node grid (False: one node at the mean input)
    pairing: bool = True  # keep the E-I pair part of the variance and of S_V(0)
    regularity: bool = True  # regular (renewal) unpaired inhibition (False: Poisson)
    independent: bool = False  # independent Poisson arrivals with the same mean rates


CONFIGURATIONS: dict[str, Configuration] = {
    "full": Configuration("joint-G2-averaged-new-none"),
    "averaging off": Configuration("joint-G2-point-new-none", averaging=False),
    "pairing off": Configuration("joint-G2-averaged-new-pairing_off", pairing=False),
    "regularity off": Configuration("joint-G2-averaged-old-none", regularity=False),
    "independent": Configuration("joint-G2-averaged-new-independent", independent=True),
}
#: mechanism -> the configuration without it (its contribution is ``full`` minus that one)
MECHANISMS = {
    "averaging over heterogeneous inputs": "averaging off",
    "E-I pairing": "pairing off",
    "inhibitory regularity": "regularity off",
}


# ---------------------------------------------------------------------------------------- #
# The law at the nodes and its moments
# ---------------------------------------------------------------------------------------- #


@dataclass
class NodeLaw(ins.Law):
    """The law of C and G at the quadrature nodes, with a regular inhibitory remainder.

    ``rate`` is the rate of one renewal train (Hz; 0 keeps the Poisson remainder), ``dead`` its
    dead time (s) and ``shape`` the gamma shape of its intervals after the dead time.
    """

    rate: float = 0.0
    dead: float = 0.0
    shape: float = 1.0

    @property
    def remainder_i(self) -> np.ndarray:
        """Unpaired recurrent inhibitory arrivals ``lambda_R`` (Hz)."""
        return self.lambda_rec_i - self.c

    @property
    def regular(self) -> np.ndarray:
        """Nodes whose inhibitory remainder is not Poisson."""
        poisson = self.dead == 0 and self.shape == 1
        return (self.remainder_i > 0) & (self.rate > 0 and not poisson)

    @property
    def cv2(self) -> float:
        """Squared coefficient of variation of the intervals of one renewal train."""
        return (1.0 - self.rate * self.dead) ** 2 / self.shape

    def reg_i(self) -> np.ndarray:
        """``lambda_R (1 - CV^2) / lambda_i``: the zero-frequency deficit of the I arrivals."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = self.remainder_i * (1.0 - self.cv2) / self.lambda_i
        return np.where(self.regular & (self.lambda_i > 0), value, 0.0)

    def unrealizable(self) -> np.ndarray:
        """True where the parameters are not a valid point process (never repaired)."""
        fixed = (self.rate, self.dead, self.shape)
        bad = not all(math.isfinite(v) for v in fixed) or self.rate < 0 or self.dead < 0
        bad = bad or not self.shape > 0
        return super().unrealizable() | bad | (self.regular & (self.rate * self.dead >= 1.0))


def moments(cell: Cell, law: NodeLaw, w: Any, *, pairing: bool = True) -> dict[str, Any]:
    """Generalized moments of G2 at held adaptation ``w`` (A), one value per node.

    ``mu`` (V), ``sigma`` (V), ``tau_v`` (s), ``tau_n = tau_v gL / C`` and the four parts of the
    variance (``variance``, V^2). ``pairing=False`` leaves the pair part out of the variance and
    of the zero-frequency power. A non-positive total gives NaN, never a repaired value.
    """
    m = ins.generalized_moments(cell, law, w)  # mean, Poisson, pair and slow parts (as in G)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g0 = cell.gL + cell.Q_e * cell.tau_e * law.lambda_e + cell.Q_i * cell.tau_i * law.lambda_i
        tau_m = cell.C / g0
        # voltage-time area of one event, U_s tau_s (V s): positive for E, negative for I
        ue = cell.Q_e * (cell.E_e - m["mu"]) / g0 * cell.tau_e
        ui = cell.Q_i * (cell.E_i - m["mu"]) / g0 * cell.tau_i
        unpaired_e = law.lambda_rec_e - law.c
        s0_poisson = law.lambda_e * ue**2 + law.lambda_i * ui**2
        s0_pair = 2.0 * ue * ui * law.c
        s0_slow = ue**2 * unpaired_e**2 * law.a_e**2 * 2.0 * law.tau_c
        var_regular, s0_regular = np.zeros_like(tau_m), np.zeros_like(tau_m)
        if law.regular.any():
            remainder = np.where(law.regular, law.remainder_i, 0.0)

            def filtered_excess(omega: np.ndarray) -> np.ndarray:
                unit = renewal_unit_excess(omega, law.rate, law.dead, law.shape)
                excess = remainder[:, None] * unit
                return excess / (
                    (1 + (omega * cell.tau_i) ** 2) * (1 + (omega * tau_m[:, None]) ** 2)
                )

            scale = 1.0 / np.minimum(cell.tau_i, tau_m)
            var_regular = ui**2 * ins._frequency_integral(filtered_excess, scale, RENEWAL_NODES)
            s0_regular = ui**2 * remainder * (law.cv2 - 1.0)
        var_pair = m["var_pair"] if pairing else np.zeros_like(tau_m)
        var = m["var_production"] + var_pair + m["var_cox"] + var_regular
        s0 = s0_poisson + (s0_pair if pairing else 0.0) + s0_slow + s0_regular
        positive = var > 0
        sigma = np.where(positive, np.sqrt(np.where(positive, var, 1.0)), np.nan)
        tau_v = np.where(positive & (s0 > 0), s0 / (2.0 * var), np.nan)
    return {
        "mu": m["mu"],
        "sigma": sigma,
        "tau_v": tau_v,
        "tau_n": tau_v * cell.gL / cell.C,
        "variance": {
            "Poisson": m["var_production"],
            "pair": var_pair,
            "slow": m["var_cox"],
            "regular": var_regular,
        },
    }


@dataclass(frozen=True)
class Support(ins.CalibrationSupport):
    """The calibration support of C and G with one more coordinate, the regularity ``reg_i``."""

    def query(self, law: NodeLaw, w_pa: Any, k_e: int = 400, k_i: int = 100) -> np.ndarray:
        plain = replace(self, coordinates=self.coordinates[:-1])
        columns = ins.CalibrationSupport.query(plain, law, w_pa, k_e, k_i)
        return np.column_stack([columns, law.reg_i()])


# ---------------------------------------------------------------------------------------- #
# The response
# ---------------------------------------------------------------------------------------- #


@dataclass
class G2Response:
    """G2 for one circuit: frozen records read with that circuit's cells and network sizes.

    ``coefficients[cell_type]`` are the ten threshold coefficients (V), ``maps`` give the paired
    fraction and the slow depth from the state, ``predictor`` holds ``h``, ``k`` and
    ``dead_time_s`` of the renewal law, ``cv_law`` the dispersion of the presynaptic rates and
    ``supports`` the calibration support of each cell type.
    """

    circuit: Circuit
    coefficients: dict[str, np.ndarray]
    maps: dict[str, ins.StatisticsMap]
    predictor: Mapping[str, Any]
    cv_law: Mapping[str, Any]
    supports: dict[str, Support]
    nodes_per_axis: int = 7
    mass_tolerance: float = 0.01

    @classmethod
    def from_record(cls, record: Mapping[str, Any], circuit: Circuit) -> G2Response:
        """Build from the bundled record (:data:`RECORD`) and a circuit."""
        folder = data.path(RECORD).parent
        supports = {}
        for ct, rule in record["supports"].items():
            points = data.load_npz(folder / rule["points"]["file"])[rule["points"]["array"]]
            supports[ct] = Support.from_record({**rule, "points": points})
        return cls(
            circuit=circuit,
            coefficients={
                ct: np.asarray(r["coefficients_V"], dtype=float)
                for ct, r in record["transfer_functions"].items()
            },
            maps={
                p: ins.StatisticsMap.from_record(r) for p, r in record["statistics_maps"].items()
            },
            predictor=record["renewal_predictor"],
            cv_law=record["dispersion"],
            supports=supports,
            nodes_per_axis=int(record["quadrature"]["nodes_per_axis"]),
            mass_tolerance=float(record["mass_tolerance"]),
        )

    def dispersion(self, nu_e: float) -> dict[str, float]:
        """Coefficient of variation of the presynaptic rates of each source at ``nu_E``."""
        out = {}
        for s in ("E", "I"):
            a, c = float(self.cv_law[s]["a"]), float(self.cv_law[s]["c"])
            with np.errstate(divide="ignore", invalid="ignore"):
                v = a if c == 0 else float(a * np.power(np.float64(nu_e), c))
            out[s] = math.sqrt(v) if (math.isfinite(v) and v >= 0) else math.nan
        return out

    def node_law(
        self, population: str, nu_e: float, nu_i: float, u_e: float, u_i: float, averaging: bool
    ) -> tuple[NodeLaw, np.ndarray, dict[str, Any]]:
        """The law at the nodes of one state, the node weights and what was read on the way."""
        c, smap = self.circuit, self.maps[population]
        # the external rate is read back from the total, as the calibration records do
        features = ins.map_features(nu_e, nu_i, (c.k_e * (nu_e + u_e)) / c.k_e - nu_e, 0.0)
        descriptors = smap.evaluate(features)
        rho, a_e = float(descriptors["rho"][0]), float(descriptors.get("a_e", [0.0])[0])
        cv = self.dispersion(nu_e)
        k_e, k_i = c.n_exc * c.p, c.n_inh * c.p  # mean recurrent in-degrees
        rec_e, rec_i = k_e * nu_e, k_i * nu_i
        mean_e, mean_i = rec_e + c.k_e * u_e, rec_i + c.k_i * u_i
        sd_e = math.sqrt(max(k_e * nu_e**2 * (1 - c.p + cv["E"] ** 2), 0.0)) if averaging else 0.0
        sd_i = math.sqrt(max(k_i * nu_i**2 * (1 - c.p + cv["I"] ** 2), 0.0)) if averaging else 0.0
        z, weight = hermite_nodes(self.nodes_per_axis)
        ze, we = (z, weight) if sd_e > 0 else (np.zeros(1), np.ones(1))
        zi, wi = (z, weight) if sd_i > 0 else (np.zeros(1), np.ones(1))
        lam_e, lam_i = np.meshgrid(mean_e + sd_e * ze, mean_i + sd_i * zi, indexing="ij")
        lam_e, lam_i = lam_e.ravel(), lam_i.ravel()
        weights = np.outer(we, wi)
        weights = (weights / weights.sum()).ravel()
        # the recurrent part of a node is the mean recurrent share of its total
        node_rec_e = (rec_e / mean_e if mean_e > 0 else 0.0) * lam_e
        node_rec_i = (rec_i / mean_i if mean_i > 0 else 0.0) * lam_i
        slow = a_e > 0
        delay = smap.delay_ticks * ins.TICK_S
        rate = float(self.predictor["h"]) * nu_i
        law = NodeLaw(
            lambda_e=node_rec_e + (lam_e - node_rec_e),  # rebuilt from its two parts
            lambda_i=node_rec_i + (lam_i - node_rec_i),
            lambda_rec_e=node_rec_e,
            lambda_rec_i=node_rec_i,
            c=rho * np.minimum(node_rec_e, node_rec_i),
            delay=delay,
            a_e=a_e if slow else 0.0,
            a_i=0.0,
            tau_c=float(smap.tau_c_s or 0.0) if slow else 0.0,
            delay_z_i=delay if slow else 0.0,
            rate=rate,
            dead=float(self.predictor["dead_time_s"]),
            shape=float(self.predictor["k"]),
        )
        lo, hi = self.predictor["support"]["nu_I_hz"]
        r_lo, r_hi = self.predictor["support"]["r_dead"]
        cv_lo, cv_hi = self.cv_law["support_nu_E_hz"]
        info = {
            "rho": rho,
            "a_e": a_e,
            "cv": cv,
            "renewal_rate": rate,
            "map_inside": bool(smap.distance_outside(features)[0] == 0.0),
            "predictor_inside": bool(lo <= nu_i <= hi and r_lo <= rate * law.dead <= r_hi),
            "dispersion_inside": bool(not averaging or cv_lo <= nu_e <= cv_hi),
        }
        return law, weights, info

    def evaluate(
        self,
        population: str,
        nu_e: float,
        nu_i: float,
        u_e: float,
        u_i: float,
        w_pa: float = 0.0,
        configuration: str | Configuration = "full",
    ) -> dict[str, Any]:
        """Population rate (Hz), flags and node values at one state, in one configuration.

        ``nu_e``, ``nu_i`` are the rates of the state, ``u_e``, ``u_i`` the external source
        rates (Hz) and ``w_pa`` the adaptation (pA; excitatory targets only). ``flags`` lists
        the flags raised (names of :mod:`sciml_mf1.input_statistics`); the rate is NaN only for
        ``unrealizable_law`` and ``undefined``. ``unsupported_mass`` is the quadrature mass
        outside the calibrated cell conditions or moments (``calibration_mass``,
        ``moment_mass``) and ``unsupported_shift`` what those nodes add to the average relative
        to the centre node (Hz).
        """
        cfg = CONFIGURATIONS[configuration] if isinstance(configuration, str) else configuration
        nu_e, nu_i, u_e, u_i, w_pa = (float(v) for v in (nu_e, nu_i, u_e, u_i, w_pa))
        cell_type = "RS" if population == "E" else "FS"
        cell = self.circuit.cell(cell_type)
        law, weights, info = self.node_law(population, nu_e, nu_i, u_e, u_i, cfg.averaging)
        poisson_remainder = {"rate": 0.0, "dead": 0.0, "shape": 1.0}
        if not cfg.regularity:
            law = replace(law, **poisson_remainder)
            info["predictor_inside"] = True  # the predictor is not used
        out: dict[str, Any] = {"rate": math.nan, "flags": [], "unsupported_mass": math.nan, **info}
        if not all(math.isfinite(v) for v in info["cv"].values()) or law.unrealizable().any():
            out["flags"] = ["unrealizable_law"]
            return out
        if cfg.independent:  # same mean rates, no pairs, no slow modulation, Poisson remainder
            law = replace(
                law, c=0.0, a_e=0.0, a_i=0.0, tau_c=0.0, delay_z_i=0.0, **poisson_remainder
            )
        w_a = w_pa * PA if population == "E" else 0.0
        m = moments(cell, law, w_a, pairing=cfg.pairing)
        v, s, t = tf.normalized(m["mu"], m["sigma"], m["tau_n"])
        threshold = ins.threshold_basis(v, s, t) @ self.coefficients[cell_type]
        rates = tf.erfc_rate(threshold, m["mu"], m["sigma"], m["tau_v"])
        calibration_exit, moment_exit, _ = self.supports[cell_type].check(
            law, w_a / PA, m, self.circuit.k_e, self.circuit.k_i
        )
        outside = calibration_exit | moment_exit
        positive = weights > 0
        defined = bool(np.all(np.isfinite(rates[positive])))
        centre = float(rates[rates.size // 2]) if cfg.averaging and rates.size % 2 else None
        masses = {
            "unsupported_mass": float(weights[outside].sum()),
            "calibration_mass": float(weights[calibration_exit].sum()),
            "moment_mass": float(weights[moment_exit].sum()),
        }
        raised = {
            "statistics_map_support_exit": not (
                out["map_inside"] and out["predictor_inside"] and out["dispersion_inside"]
            ),
            "calibration_support_exit": masses["calibration_mass"] > self.mass_tolerance,
            "moment_support_exit": masses["moment_mass"] > self.mass_tolerance,
            "undefined": not defined,
        }
        out.update(
            rate=float(weights[positive] @ rates[positive]) if defined else math.nan,
            flags=[name for name, on in raised.items() if on],
            **masses,
            unsupported_shift=(
                float((weights[outside] * (rates[outside] - centre)).sum())
                if centre is not None and math.isfinite(centre)
                else None
            ),
            nodes={
                "lambda_e": law.lambda_e,
                "lambda_i": law.lambda_i,
                "weights": weights,
                "rates": rates,
                "outside": outside,
                "mu_mV": m["mu"] * 1e3,
                "sigma_mV": m["sigma"] * 1e3,
                "tau_V_ms": m["tau_v"] * 1e3,
                "variance": m["variance"],
            },
        )
        return out


def load_record() -> dict[str, Any]:
    """The bundled record: fixed G2 records, the drive and the 16 observed states."""
    return data.load_json(data.path(RECORD))


def load_model(circuit: Circuit | None = None) -> G2Response:
    """Load G2 for a circuit (default: the b10 circuit with ``b_E = 0``, as in the ablation)."""
    return G2Response.from_record(load_record(), circuit or b10(b_e_pA=0.0))


# ---------------------------------------------------------------------------------------- #
# The ablation
# ---------------------------------------------------------------------------------------- #


def ablation(
    model: G2Response | None = None,
    configurations: Mapping[str, Configuration] = CONFIGURATIONS,
) -> dict[str, Any]:
    """Evaluate every configuration at the 16 observed b_E = 0 states (open loop).

    Returns ``keys`` (the states), ``observed`` (their rates, ``(16, 2)`` for E and I, Hz) and,
    per configuration, ``rates`` and ``residual = rates - observed`` (``(16, 2)``, Hz), the
    ``unsupported_mass`` (``(16, 2)``) and the ``flags`` (per state, per population). Only the
    record of :data:`RECORD` is read: no retained model output enters.
    """
    record = load_record()
    model = model or load_model()
    u_e, u_i = record["input_u_hz"]
    states = record["states"]
    observed = np.array([[s["nu_E"], s["nu_I"]] for s in states])
    out: dict[str, Any] = {"keys": [s["key"] for s in states], "observed": observed}
    for label, cfg in configurations.items():
        runs = [
            [
                model.evaluate(
                    p, s["nu_E"], s["nu_I"], u_e, u_i, s["W_pa"] if p == "E" else 0.0, cfg
                )
                for p in ("E", "I")
            ]
            for s in states
        ]
        rates = np.array([[r["rate"] for r in pair] for pair in runs])
        out[label] = {
            "rates": rates,
            "residual": rates - observed,
            "unsupported_mass": np.array([[r["unsupported_mass"] for r in pair] for pair in runs]),
            "flags": [[r["flags"] for r in pair] for pair in runs],
        }
    return out


def contributions(result: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Per state, ``full`` minus the configuration without each mechanism (``(16, 2)``, Hz)."""
    full = result["full"]["rates"]
    return {name: full - result[without]["rates"] for name, without in MECHANISMS.items()}
