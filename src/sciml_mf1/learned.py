r"""Two learned models fitted to network trajectories, and their guarded forecasts.

Both act on the same state as the mean field, ``x = (nu_E, nu_I, W)`` (Hz, Hz, pA), and receive
the same known drive ``u = (u_E, u_I)`` (Hz per external source). Both are built from one small
building block, a *head*: a one-hidden-layer perceptron

.. math::

   g_\theta(z) = c + v^\top \tanh(A z + a), \qquad \theta = (A, a, v, c),

with 16 hidden units and standardized inputs ``z``. The centring and scales of the inputs
(the *normalizer*) are computed once from the **training** futures only and stored with the
weights.

**MF1-MLP-TF** (:class:`ResponseField`, 146 parameters). The first-order mean field with its
two transfer functions replaced by neural ones; the rate relaxation and the adaptation equation
are kept exactly:

.. math::

   T \dot\nu_E = s_E\,\mathrm{softplus}\big(g_{RS}(f_e, f_i, W)\big) - \nu_E, \quad
   T \dot\nu_I = s_I\,\mathrm{softplus}\big(g_{FS}(f_e, f_i)\big) - \nu_I, \quad
   \dot W = -W/\tau_w + b_E \nu_E ,

with ``f_e = nu_E + u_E`` and ``f_i = nu_I + u_I``, the arguments of the erfc transfer function
(the FS head never receives ``W``). ``s`` are the training rate scales; the softplus keeps the
response positive.

**X1-MLP** (:class:`X1Field`, 357 parameters). All three derivatives are learned from the
state and the drive, with no mean-field term:

.. math::

   \dot x_c = \frac{s_c}{\tau_c}\,\big(g_c(z) + (S z)_c + s^0_c\big), \qquad
   z = \text{standardized}\,(\nu_E, \nu_I, W, u_E, u_I),

three heads plus a trained affine term ``S z + s0``. The output times ``tau = (5 ms, 5 ms,
0.5 s)`` only condition the numbers (rates move in milliseconds, adaptation in half a
second); they are not fitted and carry no biological claim. Unlike MF1-MLP-TF this field can
use the external drive and the recurrent rates separately and has no built-in ``b_E``.

**Guarded forecast.** A learned field has no calibration support to leave, so its forecasts are
checked against physical bounds instead (:func:`guarded_rollout`): the neurons have a 5 ms
refractory period, hence a 5 ms count rate lies in [0, 200] Hz and, with
``tau_w dW/dt = -W + b_E tau_w nu_E``, the adaptation in [0, 1000] pA. A forecast whose RK4
step states (0.5 ms) or 5 ms bin averages leave these bounds, or become non-finite, is
*invalid*; it is never clipped and its valid prefix and reason are recorded.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sciml_mf1.circuit import PA, Circuit
from sciml_mf1.drives import Drive

BIN_S = 0.005  # observation bin (s)
STEP_S = 0.0005  # RK4 step of the learned fields, training and forecast (s)
HORIZON_S = 4.0
RATE_MAX_HZ = 200.0  # one spike per neuron and 5 ms bin (refractory period 5 ms)
W_MAX_PA = 1000.0  # b_E tau_w RATE_MAX = 10 pA x 0.5 s x 200 Hz
TOLERANCE = 1e-9
REASONS = (
    "nonfinite",
    "negative_rate",
    "rate_above_single_spike_bound",
    "w_below_zero",
    "w_above_balance_bound",
)
VARIABLES = ("nu_E", "nu_I", "W")
CHECKPOINT_KIND = "mesoreduce.x1-learned-field/1.1.0"
MODEL_IDS = {"response": "x1_neural_response_control", "mlp": "learned_vf_x1"}
LABELS = {"response": "MF1-MLP-TF", "mlp": "X1-MLP"}


# ---------------------------------------------------------------------------------------- #
# Train-only standardization
# ---------------------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Normalizer:
    """Train-only centring and scales of the state ``x``, the drive ``u`` and ``f = nu + u``."""

    x_mean: tuple[float, float, float]
    x_scale: tuple[float, float, float]
    u_mean: tuple[float, float]
    u_scale: tuple[float, float]
    f_mean: tuple[float, float]
    f_scale: tuple[float, float]
    fixed_inputs: tuple[str, ...] = ()
    rule: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "x_mean": list(self.x_mean),
            "x_scale": list(self.x_scale),
            "u_mean": list(self.u_mean),
            "u_scale": list(self.u_scale),
            "f_mean": list(self.f_mean),
            "f_scale": list(self.f_scale),
            "fixed_inputs": list(self.fixed_inputs),
            "rule": self.rule,
            "units": {"x": ["Hz", "Hz", "pA"], "u": ["Hz", "Hz"], "f": ["Hz", "Hz"]},
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Normalizer:
        return cls(
            x_mean=tuple(record["x_mean"]),
            x_scale=tuple(record["x_scale"]),
            u_mean=tuple(record["u_mean"]),
            u_scale=tuple(record["u_scale"]),
            f_mean=tuple(record["f_mean"]),
            f_scale=tuple(record["f_scale"]),
            fixed_inputs=tuple(record.get("fixed_inputs", ())),
            rule=str(record.get("rule", "")),
        )

    @classmethod
    def from_training(cls, bins: np.ndarray, drive_steps: np.ndarray) -> Normalizer:
        """Fit from the training futures: every 5 ms bin of every future, equally weighted.

        ``bins`` is ``(n, n_bins, 3)`` (trial-mean targets) and ``drive_steps`` the drive per
        0.5 ms step ``(n, 10 n_bins, 2)``; population mean and standard deviation (ddof 0).
        """
        n, n_bins = bins.shape[0], bins.shape[1]
        x = np.asarray(bins, dtype=float).reshape(-1, 3)
        u = np.asarray(drive_steps, float).reshape(n, n_bins, -1, 2).mean(axis=2).reshape(-1, 2)
        f = x[:, :2] + u

        def scale(v: np.ndarray) -> tuple[float, ...]:
            return tuple(float(s) if s > 0 else 1.0 for s in v.std(axis=0))

        fixed = tuple(name for name, s in zip(("u_E", "u_I"), u.std(axis=0), strict=True) if s == 0)
        return cls(
            x_mean=tuple(float(v) for v in x.mean(axis=0)),
            x_scale=scale(x),
            u_mean=tuple(float(v) for v in u.mean(axis=0)),
            u_scale=scale(u),
            f_mean=tuple(float(v) for v in f.mean(axis=0)),
            f_scale=scale(f),
            fixed_inputs=fixed,
            rule="every 5 ms bin of every training future of the fit's subset, equally "
            "weighted; population mean and standard deviation (ddof 0)",
        )


# ---------------------------------------------------------------------------------------- #
# One head: g(z) = c + v . tanh(A z + a)
# ---------------------------------------------------------------------------------------- #


def n_head_parameters(hidden: int, d_in: int) -> int:
    """Parameter count of one head: ``A (H x d)``, ``a (H)``, ``v (H)``, ``c``."""
    return hidden * d_in + 2 * hidden + 1


def pack(a_mat: np.ndarray, bias: np.ndarray, v: np.ndarray, c: float) -> np.ndarray:
    """Concatenate ``(A, a, v, c)`` into the flat parameter layout of a head."""
    return np.concatenate([np.ravel(a_mat), np.ravel(bias), np.ravel(v), [float(c)]])


def unpack(theta: np.ndarray, hidden: int, d_in: int):
    """Split a head's parameters into ``(A, a, v, c)``."""
    h, d = hidden, d_in
    return (
        theta[: h * d].reshape(h, d),
        theta[h * d : h * d + h],
        theta[h * d + h : h * d + 2 * h],
        float(theta[-1]),
    )


def weight_mask(hidden: int, d_in: int) -> np.ndarray:
    """Ridge mask of one head: the weights ``A`` and ``v``, never the biases."""
    mask = np.zeros(n_head_parameters(hidden, d_in), dtype=bool)
    mask[: hidden * d_in] = True
    mask[hidden * d_in + hidden : hidden * d_in + 2 * hidden] = True
    return mask


def head(theta: np.ndarray, hidden: int, z: np.ndarray, derivatives: bool = False):
    """Evaluate one head on ``z (n, d)``.

    Returns ``{"g"}`` and, with ``derivatives``, also ``"dz" (n, d)`` (input gradient) and
    ``"dtheta" (n, p)`` (parameter gradient in the :func:`pack` order).
    """
    a_mat, bias, v, c = unpack(np.asarray(theta, dtype=float), hidden, z.shape[1])
    t = np.tanh(z @ a_mat.T + bias)
    g = t @ v + c
    if not derivatives:
        return {"g": g}
    vs = v[None, :] * (1.0 - t * t)
    d_a = (vs[:, :, None] * z[:, None, :]).reshape(z.shape[0], hidden * z.shape[1])
    dtheta = np.hstack([d_a, vs, t, np.ones((z.shape[0], 1))])
    return {"g": g, "dz": vs @ a_mat, "dtheta": dtheta}


def softplus(g: np.ndarray) -> np.ndarray:
    """Stable ``log(1 + exp(g))``."""
    g = np.asarray(g, dtype=float)
    return np.maximum(g, 0.0) + np.log1p(np.exp(-np.abs(g)))


def sigmoid(g: np.ndarray) -> np.ndarray:
    """Derivative of the softplus."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(g, dtype=float)))


def _random_head(rng: np.random.Generator, hidden: int, d_in: int, c: float) -> np.ndarray:
    """``A ~ N(0, 1/d)``, bias ``~ N(0, 0.25)``, ``v ~ N(0, 0.01/H)``; output bias ``c``."""
    return pack(
        rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(hidden, d_in)),
        rng.normal(0.0, 0.5, size=hidden),
        rng.normal(0.0, 0.1 / math.sqrt(hidden), size=hidden),
        float(c),
    )


# ---------------------------------------------------------------------------------------- #
# The two fields
# ---------------------------------------------------------------------------------------- #


class _Field:
    """Shared part: normalizer arrays and the drift interface.

    ``drift(theta, x, u)`` returns ``(S, 3)`` in Hz/s, Hz/s, pA/s for ``x (S, 3)`` and
    ``u (S, 2)``. ``drift_blocks`` also returns ``d drift / d x`` ``(S, 3, 3)`` and the
    nonzero blocks ``(row, columns, values)`` of ``d drift / d theta``: the exact derivatives
    the training uses.
    """

    kind = ""
    n_params = 0

    def __init__(self, normalizer: Normalizer) -> None:
        self.normalizer = normalizer
        self.xm = np.asarray(normalizer.x_mean, dtype=float)
        self.xs = np.asarray(normalizer.x_scale, dtype=float)
        self.um = np.asarray(normalizer.u_mean, dtype=float)
        self.us = np.asarray(normalizer.u_scale, dtype=float)

    def drift(self, theta: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.drift_blocks(theta, x, u, jacobians=False)[0]

    def drift_blocks(self, theta, x, u, *, jacobians=True):
        raise NotImplementedError


class ResponseField(_Field):
    """MF1-MLP-TF: neural transfer functions inside the unchanged MF1 equations."""

    kind = "response"

    def __init__(
        self,
        normalizer: Normalizer,
        *,
        closure_time_s: float = 0.005,
        tau_w_s: float = 0.5,
        b_pa: float = 10.0,
        hidden: int = 16,
        ridge_rule: str = "weights",
    ) -> None:
        super().__init__(normalizer)
        self.hidden = int(hidden)
        self.big_t = float(closure_time_s)  # the MF1 relaxation time T
        self.tau_w = float(tau_w_s)
        self.b = float(b_pa)  # RS adaptation increment in pA (W is in pA, rates in Hz)
        self.ridge_rule = str(ridge_rule)
        self.fm = np.asarray(normalizer.f_mean, dtype=float)
        self.fs = np.asarray(normalizer.f_scale, dtype=float)
        self.p_rs = n_head_parameters(self.hidden, 3)
        self.p_fs = n_head_parameters(self.hidden, 2)
        self.n_params = self.p_rs + self.p_fs

    def slices(self) -> tuple[slice, slice]:
        """Parameter slices of the RS head ``(f_e, f_i, W)`` and the FS head ``(f_e, f_i)``."""
        return slice(0, self.p_rs), slice(self.p_rs, self.n_params)

    def penalty_mask(self) -> np.ndarray:
        return np.concatenate([weight_mask(self.hidden, 3), weight_mask(self.hidden, 2)])

    def initial_theta(self, rng: np.random.Generator) -> np.ndarray:
        """Random hidden layers; the output bias starts each response at the training mean."""
        heads = []
        for c, d in ((0, 3), (1, 2)):
            target = self.xm[c] / self.xs[c]
            heads.append(_random_head(rng, self.hidden, d, float(np.log(np.expm1(target)))))
        return np.concatenate(heads)

    def _inputs(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = x[:, :2] + u
        zf = (f - self.fm) / self.fs
        z_rs = np.column_stack([zf, (x[:, 2] - self.xm[2]) / self.xs[2]])
        return z_rs, zf

    def response(self, theta: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """The two learned transfer functions ``(F_E, F_I)`` in Hz, shape ``(S, 2)``."""
        x, u = np.atleast_2d(x).astype(float), np.atleast_2d(u).astype(float)
        z_rs, z_fs = self._inputs(x, u)
        s_rs, s_fs = self.slices()
        h_rs = head(theta[s_rs], self.hidden, z_rs)["g"]
        h_fs = head(theta[s_fs], self.hidden, z_fs)["g"]
        return np.column_stack([self.xs[0] * softplus(h_rs), self.xs[1] * softplus(h_fs)])

    def drift_blocks(self, theta, x, u, *, jacobians=True):
        x, u = np.atleast_2d(x).astype(float), np.atleast_2d(u).astype(float)
        n = x.shape[0]
        z_rs, z_fs = self._inputs(x, u)
        s_rs, s_fs = self.slices()
        out_rs = head(theta[s_rs], self.hidden, z_rs, jacobians)
        out_fs = head(theta[s_fs], self.hidden, z_fs, jacobians)
        heads = ((0, out_rs, s_rs), (1, out_fs, s_fs))
        g = np.empty((n, 3))
        for c, out, _ in heads:
            g[:, c] = (self.xs[c] * softplus(out["g"]) - x[:, c]) / self.big_t
        g[:, 2] = -x[:, 2] / self.tau_w + self.b * x[:, 0]
        if not jacobians:
            return g, None, []
        gx = np.zeros((n, 3, 3))
        blocks = []
        for c, out, sl in heads:
            k = self.xs[c] * sigmoid(out["g"]) / self.big_t
            gx[:, c, 0] = k * out["dz"][:, 0] / self.fs[0]
            gx[:, c, 1] = k * out["dz"][:, 1] / self.fs[1]
            if c == 0:
                gx[:, c, 2] = k * out["dz"][:, 2] / self.xs[2]
            gx[:, c, c] -= 1.0 / self.big_t
            blocks.append((c, sl, k[:, None] * out["dtheta"]))
        gx[:, 2, 0] = self.b
        gx[:, 2, 2] = -1.0 / self.tau_w
        return g, gx, blocks

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_params": self.n_params,
            "hidden": self.hidden,
            "heads": {"RS": ["f_e", "f_i", "W_E"], "FS": ["f_e", "f_i"]},
            "argument_rule": "f_e = nu_E + u_E, f_i = nu_I + u_I; FS uses W_I = 0",
            "output": "s_a softplus(head_a) Hz",
            "equations": "T nu_a' = G_a - nu_a; W' = -W / tau_w + b nu_E (exact mean balance)",
            "closure_time_s": self.big_t,
            "tau_w_s": self.tau_w,
            "b_pa": self.b,
            "ridge_rule": self.ridge_rule,
        }


class X1Field(_Field):
    """X1-MLP: three heads on ``(nu_E, nu_I, W, u_E, u_I)`` plus a trained affine term."""

    kind = "mlp"
    D_IN = 5
    ROWS = 3

    def __init__(
        self,
        normalizer: Normalizer,
        *,
        hidden: int = 16,
        skip: bool = True,
        output_time_s: Sequence[float] = (0.005, 0.005, 0.5),
        ridge_rule: str = "weights",
    ) -> None:
        super().__init__(normalizer)
        self.hidden = int(hidden)
        self.skip = bool(skip)
        self.tau = np.asarray(output_time_s, dtype=float)
        self.ridge_rule = str(ridge_rule)
        self.head_params = n_head_parameters(self.hidden, self.D_IN)
        self.skip_params = self.ROWS * (self.D_IN + 1) if self.skip else 0
        self.n_params = self.ROWS * self.head_params + self.skip_params

    def slices(self) -> list[slice]:
        """Parameter slices of the three heads (rows ``nu_E``, ``nu_I``, ``W``)."""
        p = self.head_params
        return [slice(c * p, (c + 1) * p) for c in range(self.ROWS)]

    def skip_slices(self) -> tuple[slice, slice]:
        """Slices of the affine term: ``S`` (3 x 5, row-major) and ``s0`` (3)."""
        base = self.ROWS * self.head_params
        return (
            slice(base, base + self.ROWS * self.D_IN),
            slice(base + self.ROWS * self.D_IN, base + self.skip_params),
        )

    def skip_matrices(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.skip:
            return np.zeros((self.ROWS, self.D_IN)), np.zeros(self.ROWS)
        mat, vec = self.skip_slices()
        return theta[mat].reshape(self.ROWS, self.D_IN), theta[vec]

    def penalty_mask(self) -> np.ndarray:
        """Ridge on the head weights; the affine term and the biases are never penalized."""
        mask = np.concatenate([weight_mask(self.hidden, self.D_IN)] * self.ROWS)
        return np.concatenate([mask, np.zeros(self.skip_params, dtype=bool)])

    def initial_theta(self, rng: np.random.Generator) -> np.ndarray:
        """Random near-zero heads and a zero affine term (the field starts close to zero)."""
        heads = [_random_head(rng, self.hidden, self.D_IN, 0.0) for _ in range(self.ROWS)]
        return np.concatenate([*heads, np.zeros(self.skip_params)])

    def _z(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.hstack([(x - self.xm) / self.xs, (u - self.um) / self.us])

    def drift_blocks(self, theta, x, u, *, jacobians=True):
        x, u = np.atleast_2d(x).astype(float), np.atleast_2d(u).astype(float)
        z = self._z(x, u)
        scale = self.xs[: self.ROWS] / self.tau
        n = x.shape[0]
        g = np.empty((n, self.ROWS))
        gx = np.empty((n, self.ROWS, 3)) if jacobians else None
        blocks: list[tuple[int, slice, np.ndarray]] = []
        s_mat, s_vec = self.skip_matrices(theta)
        for c, sl in enumerate(self.slices()):
            out = head(theta[sl], self.hidden, z, jacobians)
            g[:, c] = scale[c] * (out["g"] + z @ s_mat[c] + s_vec[c])
            if jacobians:
                gx[:, c, :] = scale[c] * (out["dz"][:, :3] + s_mat[c, :3]) / self.xs[None, :]
                blocks.append((c, sl, scale[c] * out["dtheta"]))
        if jacobians and self.skip:
            mat, vec = self.skip_slices()
            d = self.D_IN
            for c in range(self.ROWS):
                blocks.append((c, slice(mat.start + c * d, mat.start + (c + 1) * d), scale[c] * z))
                blocks.append(
                    (c, slice(vec.start + c, vec.start + c + 1), scale[c] * np.ones((n, 1)))
                )
        return g, gx, blocks

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "version": 2,
            "n_params": self.n_params,
            "hidden": self.hidden,
            "inputs": ["nu_E", "nu_I", "W", "u_E", "u_I"],
            "activation": "tanh",
            "skip": self.skip,
            "output_time_s": [float(t) for t in self.tau],
            "output_scale": "D_x[c] / output_time_s[c] (numerical conditioning)",
            "ridge_rule": self.ridge_rule,
            "heads": ["nu_E", "nu_I", "W"],
        }


def build_field(record: Mapping[str, Any], normalizer: Normalizer) -> _Field:
    """Rebuild a field from its architecture record."""
    if record["kind"] == "response":
        return ResponseField(
            normalizer,
            closure_time_s=float(record["closure_time_s"]),
            tau_w_s=float(record["tau_w_s"]),
            b_pa=float(record["b_pa"]),
            hidden=int(record["hidden"]),
            ridge_rule=str(record.get("ridge_rule", "weights")),
        )
    if record["kind"] == "mlp":
        if isinstance(record["hidden"], list | tuple):
            raise ValueError("only the one-layer fields of the paper are provided here")
        return X1Field(
            normalizer,
            hidden=int(record["hidden"]),
            skip=bool(record.get("skip", False)),
            output_time_s=tuple(float(t) for t in record.get("output_time_s", (0.1, 0.1, 0.1))),
            ridge_rule=str(record.get("ridge_rule", "weights")),
        )
    raise ValueError(f"unknown field kind {record['kind']!r}")


# ---------------------------------------------------------------------------------------- #
# Checkpoints: weights, normalizer, architecture and solver in one verified JSON file
# ---------------------------------------------------------------------------------------- #


@dataclass
class Model:
    """A frozen learned model: its field, parameters and the record they came from."""

    field: _Field
    theta: np.ndarray
    record: dict[str, Any]

    @property
    def name(self) -> str:
        ident = self.record.get("identity", {})
        stage = ident.get("stage")
        return f"{ident.get('name')}:{stage}" if stage else str(ident.get("name"))

    @property
    def label(self) -> str:
        return LABELS[self.field.kind]

    def drift(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.field.drift(self.theta, x, u)


def content_sha256(record: Mapping[str, Any]) -> str:
    """Digest of a checkpoint's content (everything except the digest itself)."""
    body = {k: v for k, v in record.items() if k != "content_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkpoint_record(
    field: _Field,
    theta: np.ndarray,
    *,
    identity: Mapping[str, Any],
    solver: Mapping[str, Any] | None = None,
    training: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a self-contained checkpoint (exact float round trip) with its content digest."""
    body: dict[str, Any] = {
        "kind": CHECKPOINT_KIND,
        "model_id": MODEL_IDS[field.kind],
        "field": field.to_record(),
        "normalizer": field.normalizer.to_record(),
        "theta": [float(v) for v in np.asarray(theta, dtype=float)],
        "identity": dict(identity),
        "solver": dict(solver or {"method": "rk4", "step_s": STEP_S, "bin_s": BIN_S}),
        "training": dict(training or {}),
    }
    body["content_sha256"] = content_sha256(body)
    return body


def load_checkpoint(source: str | Path | Mapping[str, Any]) -> Model:
    """Load a checkpoint and verify its content digest, architecture and solver."""
    record = (
        dict(source)
        if isinstance(source, Mapping)
        else json.loads(Path(source).read_text(encoding="utf-8"))
    )
    if record.get("kind") != CHECKPOINT_KIND:
        raise ValueError(f"not a learned-field checkpoint: {record.get('kind')!r}")
    if content_sha256(record) != record.get("content_sha256"):
        raise ValueError("checkpoint content does not match its recorded digest")
    solver = record["solver"]
    if solver["method"] != "rk4" or float(solver["bin_s"]) != BIN_S:
        raise ValueError(f"unexpected checkpoint solver {dict(solver)}")
    field = build_field(record["field"], Normalizer.from_record(record["normalizer"]))
    theta = np.asarray(record["theta"], dtype=float)
    if theta.shape != (field.n_params,):
        raise ValueError("checkpoint parameter count does not match its architecture")
    return Model(field, theta, record)


# ---------------------------------------------------------------------------------------- #
# Guarded RK4 forecast
# ---------------------------------------------------------------------------------------- #

_NONE = -1


def _codes(x: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """First reason code and affected variable of each state ``(S, 3)`` (``-1``: inside)."""
    reason = np.full(x.shape[0], _NONE)
    variable = np.full(x.shape[0], _NONE)

    def mark(mask: np.ndarray, code: str, var: int | np.ndarray) -> None:
        new = mask & (reason == _NONE)
        reason[new] = REASONS.index(code)
        variable[new] = var[new] if isinstance(var, np.ndarray) else var

    bad = ~np.isfinite(x)
    mark(bad.any(axis=1), "nonfinite", bad.argmax(axis=1))
    with np.errstate(invalid="ignore"):
        for c in (0, 1):
            mark(x[:, c] < -tol, "negative_rate", c)
            mark(x[:, c] > RATE_MAX_HZ + tol, "rate_above_single_spike_bound", c)
        mark(x[:, 2] < -tol, "w_below_zero", 2)
        mark(x[:, 2] > W_MAX_PA + tol, "w_above_balance_bound", 2)
    return reason, variable


def guarded_rollout(
    drift: Any,
    x0: np.ndarray,
    drive_steps: np.ndarray,
    *,
    step: float = STEP_S,
    steps_per_bin: int = 10,
    tolerance: float = TOLERANCE,
) -> dict[str, np.ndarray]:
    """Fixed-step RK4 bin averages of a batch, with the physical guard on every step state.

    ``drift(x, u)`` returns ``(S, 3)``; ``drive_steps`` is ``(S, n_steps, 2)``, the held drive
    of each step (the drive is piecewise constant on 0.5 ms holds, so one value per step).
    Nothing is clipped: the rollout is integrated to its end, and ``valid_bins`` counts the
    complete bins before the first step state outside the bounds (``stop_step``; ``reason``
    and ``variable`` are codes into :data:`REASONS` and :data:`VARIABLES`, ``-1`` if none).
    """
    x = np.array(x0, dtype=float)
    s, n_steps = drive_steps.shape[0], drive_steps.shape[1]
    n_bins = n_steps // steps_per_bin
    h = float(step)
    width = h * steps_per_bin
    bins = np.empty((s, n_bins, 3))
    q = np.zeros((s, 3))
    reason, variable = _codes(x, tolerance)
    stop = np.where(reason != _NONE, 0, _NONE)
    lowest, highest = x.copy(), x.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(n_steps):
            u = drive_steps[:, j]
            k1 = drift(x, u)
            k2 = drift(x + 0.5 * h * k1, u)
            k3 = drift(x + 0.5 * h * k2, u)
            k4 = drift(x + h * k3, u)
            q += h * x + h * h * (k1 + k2 + k3) / 6.0
            x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            code, var = _codes(x, tolerance)
            new = (code != _NONE) & (stop == _NONE)
            stop[new], reason[new], variable[new] = j + 1, code[new], var[new]
            lowest, highest = np.fmin(lowest, x), np.fmax(highest, x)
            if (j + 1) % steps_per_bin == 0:
                bins[:, (j + 1) // steps_per_bin - 1] = q / width
                q[:] = 0.0
    valid_bins = np.where(stop == _NONE, n_bins, np.maximum(stop, 0) // steps_per_bin)
    return {
        "bins": bins,
        "stop_step": stop,
        "reason": reason,
        "variable": variable,
        "valid_bins": valid_bins,
        "lowest": lowest,
        "highest": highest,
        "final_state": x,
    }


def rollout_records(run: Mapping[str, np.ndarray], *, step: float = STEP_S) -> list[dict]:
    """One eligibility record per rollout: step states *and* projected 5 ms bins checked."""
    bins = run["bins"]
    s, n_bins, _ = bins.shape
    flat_reason, flat_var = _codes(bins.reshape(-1, 3), TOLERANCE)
    flat_reason, flat_var = flat_reason.reshape(s, n_bins), flat_var.reshape(s, n_bins)
    bad = flat_reason != _NONE
    out = []
    for i in range(s):
        internal = int(run["reason"][i])
        first = int(bad[i].argmax()) if bad[i].any() else _NONE
        projected = int(flat_reason[i, first]) if first != _NONE else _NONE
        code = internal if internal != _NONE else projected
        var = int(run["variable"][i]) if internal != _NONE else int(flat_var[i, max(first, 0)])
        prefix = int(run["valid_bins"][i])
        if projected != _NONE:
            prefix = min(prefix, first)
        out.append(
            {
                "valid": code == _NONE,
                "reason": None if code == _NONE else REASONS[code],
                "variable": None if code == _NONE else VARIABLES[var],
                "internal_stop_s": (
                    None if internal == _NONE else float(run["stop_step"][i]) * float(step)
                ),
                "first_bin_outside": None if projected == _NONE else first,
                "valid_bins": prefix if code != _NONE else n_bins,
                "lowest": [float(v) for v in run["lowest"][i]],
                "highest": [float(v) for v in run["highest"][i]],
            }
        )
    return out


def eligibility_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of a set of eligibility records (the validity line of a table)."""
    reasons: dict[str, int] = {}
    for r in records:
        if not r["valid"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    stops = [r["internal_stop_s"] for r in records if r["internal_stop_s"] is not None]
    return {
        "rollouts": len(records),
        "valid": len(records) - sum(reasons.values()),
        "all_valid": not reasons,
        "reasons": reasons,
        "first_internal_stop_s": min(stops) if stops else None,
        "shortest_valid_prefix_bins": min((r["valid_bins"] for r in records), default=None),
    }


def drive_steps(
    drives: Sequence[Drive], horizon: float = HORIZON_S, hold: float = 0.0005
) -> np.ndarray:
    """The held drive of every 0.5 ms hold of each case, ``(n_cases, n_holds, 2)``.

    Every waveform is sampled and held on a 0.5 ms clock, so the value at the midpoint of a
    hold is the value delivered throughout it.
    """
    n = round(horizon / hold)
    times = np.arange(n) * hold + 0.5 * hold
    return np.stack([d.evaluate(times) for d in drives])


def forecast(
    model: Model,
    x0: np.ndarray,
    drives: Sequence[Drive] | np.ndarray,
    circuit: Circuit | None = None,
    *,
    horizon: float = HORIZON_S,
) -> dict[str, Any]:
    """Guarded 4 s forecast of a frozen learned model from past-only starts.

    Parameters
    ----------
    model
        A :class:`Model` from :func:`load_checkpoint`.
    x0
        Starts ``(n, 3)`` in (Hz, Hz, pA).
    drives
        One :class:`~sciml_mf1.drives.Drive` per case in forecast time, or the held drive
        per 0.5 ms hold as an array ``(n, n_holds, 2)``.
    circuit
        Optional circuit of a changed physiology. MF1-MLP-TF keeps the exact adaptation
        equation, so the circuit's ``b_E`` replaces the one it was trained with; it has no
        input for the synaptic decays. X1-MLP reads no circuit parameter at all.

    Returns
    -------
    dict
        ``bins (n, 800, 3)``, ``valid (n,)`` and the eligibility ``records``.
    """
    field = model.field
    if circuit is not None and field.kind == "response":
        field = build_field(
            {**field.to_record(), "b_pa": float(np.round(circuit.b_e / PA, 9))},
            field.normalizer,
        )
    steps = model.record["solver"]["step_s"]
    u = drive_steps(drives, horizon) if not isinstance(drives, np.ndarray) else drives
    per_hold = round(0.0005 / steps)  # number of steps per 0.5 ms hold (1 by default)
    if per_hold > 1:
        u = np.repeat(u, per_hold, axis=1)
    # Repeat each held input value across the RK4 substeps within that hold,
    # so the drive is piecewise constant on O.5 ms holds.
    theta = model.theta  # learned weights and biases loaded at checkpoint
    run = guarded_rollout(  # RK4 numerical integration with guard on physical bounds
        lambda x, uu: field.drift(theta, x, uu),
        np.atleast_2d(np.asarray(x0, dtype=float)),
        np.asarray(u, dtype=float),
        step=float(steps),
        steps_per_bin=round(BIN_S / float(steps)),
    )
    # The rollout records contain the validity of each case, the reason for any invalidity
    records = rollout_records(run, step=float(steps))
    return {
        "bins": run["bins"],
        "valid": np.array([r["valid"] for r in records]),
        "records": records,
    }
