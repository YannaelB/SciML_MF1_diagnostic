"""The known external input u(t) = (u_E, u_I): rates of each external Poisson source, in Hz.

Every simulation is a 6 s preparation at u_E = 2.5 Hz, u_I = 0 Hz followed by a 4 s *history*.
A history is a sum of elementary waveforms (level segments, raised cosines, asymmetric
Gaussians, ramps), each sampled and held on a 0.5 ms clock. A history *definition* is a small
dictionary written in forecast time (0 = the 6 s edge)::

    {"name": ..., "levels": {"E": [[t0, level], ...], "I": [[t0, level], ...]},
     "components": [{"pop": "E", "kind": "raised_cosine", "amplitude": ..., ...}, ...]}

:func:`forecast_drive` turns a definition into the drive seen by a mean-field forecast and
:func:`simulation_drive` into the drive of the whole 10 s network simulation.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PREP_S = 6.0  # preparation duration (s)
HORIZON_S = 4.0  # forecast horizon (s)
HOLD_S = 0.0005  # sample-and-hold period of every non-constant channel (s)
PREP_LEVEL = {"E": 2.5, "I": 0.0}  # external source rates during the preparation (Hz)
ENDPOINTS = ("external_exc", "external_inh")
_TARGET = {"E": "external_exc", "I": "external_inh"}


@dataclass(frozen=True)
class Channel:
    """One waveform added to one external pool ("external_exc" or "external_inh")."""

    target: str
    waveform: str = "constant"  # constant | pulse | ramp | asymmetric_gaussian | raised_cosine
    baseline: float = 0.0
    amplitude: float = 0.0
    t_on: float = 0.0
    t_off: float | None = None
    sigma_before: float | None = None
    sigma_after: float | None = None
    frequency_hz: float | None = None
    hold_s: float | None = None

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        """Value at ``times`` (s). With ``hold_s`` the waveform is sampled at the left edge."""
        times = np.asarray(times, dtype=float)
        if self.hold_s is not None:
            # left sample edge k * hold; 1 / hold is an integer here, so k / (1 / hold) is exact
            index = np.floor(times / self.hold_s + 1e-9)
            per_second = round(1.0 / self.hold_s)
            if per_second > 0 and abs(per_second * self.hold_s - 1.0) <= 1e-12:
                times = index / per_second
            else:
                times = index * self.hold_s
        out = np.full(times.shape, float(self.baseline))
        t_off = np.inf if self.t_off is None else self.t_off
        active = (times >= self.t_on) & (times < t_off)
        if self.waveform == "constant":
            return out
        if self.waveform == "pulse":
            out[active] += self.amplitude
        elif self.waveform == "ramp":
            out[active] += self.amplitude * (times[active] - self.t_on) / (t_off - self.t_on)
        elif self.waveform == "asymmetric_gaussian":
            sigma = np.where(times < self.t_on, self.sigma_before, self.sigma_after)
            out += self.amplitude * np.exp(-0.5 * ((times - self.t_on) / sigma) ** 2)
        elif self.waveform == "raised_cosine":
            out[active] += self.amplitude * (
                1.0 - np.cos(2.0 * np.pi * self.frequency_hz * (times[active] - self.t_on))
            )
        else:
            raise ValueError(f"unknown waveform {self.waveform!r}")
        return out


@dataclass(frozen=True)
class Drive:
    """A named sum of channels; :meth:`evaluate` returns ``(len(times), 2)`` = (u_E, u_I) in Hz."""

    name: str
    channels: tuple[Channel, ...]

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        out = np.zeros((times.size, 2))
        for ch in self.channels:
            out[:, ENDPOINTS.index(ch.target)] += ch.evaluate(times)
        return out

    def on_bins(self, horizon: float = HORIZON_S, bin_s: float = 0.005, dt: float = 0.0005):
        """Mean drive per observation bin, ``(n_bins, 2)`` (for plots)."""
        n = round(horizon / dt)
        u = self.evaluate(np.arange(n) * dt + 0.5 * dt)
        return u.reshape(round(horizon / bin_s), -1, 2).mean(axis=1)


def _channels(definition: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Absolute-time channels of one history definition (preparation pulse first)."""
    out: list[dict[str, Any]] = [
        {
            "target": _TARGET["E"],
            "waveform": "pulse",
            "baseline": PREP_LEVEL["E"],
            "amplitude": -PREP_LEVEL["E"],
            "t_on": PREP_S,
            "t_off": PREP_S + HORIZON_S,
        },
        {"target": _TARGET["I"], "waveform": "constant", "baseline": 0.0},
    ]
    for pop in ("E", "I"):
        segments = definition["levels"][pop]
        edges = [s[0] for s in segments] + [HORIZON_S]
        if abs(edges[0]) > 1e-12 or any(b <= a for a, b in itertools.pairwise(edges)):
            raise ValueError(f"{definition['name']}: {pop} level segments must tile [0, 4) s.")
        for (t0, level), t1 in zip(segments, edges[1:], strict=True):
            if level < 0:
                raise ValueError(f"{definition['name']}: negative {pop} level {level}.")
            if level > 0:
                out.append(
                    {
                        "target": _TARGET[pop],
                        "waveform": "pulse",
                        "baseline": 0.0,
                        "amplitude": float(level),
                        "t_on": round(PREP_S + t0, 6),
                        "t_off": round(PREP_S + t1, 6),
                    }
                )
    for c in definition["components"]:
        ch: dict[str, Any] = {
            "target": _TARGET[c["pop"]],
            "waveform": c["kind"],
            "baseline": 0.0,
            "amplitude": float(c["amplitude"]),
        }
        if c["kind"] == "raised_cosine":
            ch["t_on"] = round(PREP_S + c["t_on"], 6)
            ch["t_off"] = None if c.get("t_off") is None else round(PREP_S + c["t_off"], 6)
            ch["frequency_hz"] = float(c["frequency_hz"])
        elif c["kind"] == "asymmetric_gaussian":
            ch["t_on"] = round(PREP_S + c["t_peak"], 6)
            ch["t_off"] = None
            ch["sigma_before"] = float(c["sigma_before"])
            ch["sigma_after"] = float(c["sigma_after"])
        elif c["kind"] == "ramp":
            ch["t_on"] = round(PREP_S + c["t_on"], 6)
            ch["t_off"] = round(PREP_S + c["t_off"], 6)
        else:
            raise ValueError(f"unknown component kind {c['kind']!r}")
        out.append(ch)
    for ch in out:
        if ch["waveform"] != "constant":
            ch["hold_s"] = HOLD_S
    return out


def simulation_drive(definition: Mapping[str, Any]) -> Drive:
    """The drive of the whole simulation: 6 s preparation, then the history (absolute time)."""
    return Drive(str(definition["name"]), tuple(Channel(**ch) for ch in _channels(definition)))


def forecast_drive(definition: Mapping[str, Any]) -> Drive:
    """The history alone in forecast time (0 = the 6 s edge), as a mean field receives it."""
    chans = []
    for ch in _channels(definition)[1:]:
        ch = dict(ch)
        if "t_on" in ch:
            ch["t_on"] = round(ch["t_on"] - PREP_S, 6)
        if ch.get("t_off") is not None:
            ch["t_off"] = round(ch["t_off"] - PREP_S, 6)
        chans.append(Channel(**ch))
    return Drive(str(definition["name"]), tuple(chans))


def constant_drive(u_e: float, u_i: float = 0.0, name: str = "constant") -> Drive:
    """A constant drive (Hz per external source)."""
    return Drive(
        name,
        (
            Channel(_TARGET["E"], "constant", baseline=float(u_e)),
            Channel(_TARGET["I"], "constant", baseline=float(u_i)),
        ),
    )


def midpoint_samples(drive: Drive, horizon: float, step: float) -> np.ndarray:
    """Held drive at the midpoint of every integration step, ``(n_steps, 2)``."""
    n = round(horizon / step)
    return drive.evaluate(np.arange(n) * step + 0.5 * step)


def stack_midpoints(drives: Sequence[Drive], horizon: float, step: float) -> np.ndarray:
    """``(n_steps, n_cases, 2)`` midpoint samples of several drives."""
    return np.ascontiguousarray(
        np.stack([midpoint_samples(d, horizon, step) for d in drives]).transpose(1, 0, 2)
    )
