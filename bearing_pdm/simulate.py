"""Synthetic bearing vibration generator.

Real bearing datasets (e.g. CWRU) need a manual download, so this module simulates the
physics that matters for the pipeline: shaft harmonics, broadband noise and, for faulty
bearings, a train of resonance bursts repeating at the outer-race fault frequency (BPFO).
Healthy bearings can also carry sporadic, non-periodic impacts, which makes kurtosis alone
an unreliable alarm and shows why frequency-domain features matter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS = 12_000  # sampling rate in Hz
WINDOW_S = 1.0  # window length in seconds

# Fault-frequency multipliers of the shaft frequency (6205-2RS drive-end bearing, as in CWRU).
ORDERS = {"bpfo": 3.5848, "bpfi": 5.4152, "bsf": 4.7135, "ftf": 0.39828}

RESONANCE_HZ = 3_200.0  # structural resonance excited by each impact
RESONANCE_TAU = 0.0008  # decay time constant in seconds


@dataclass(frozen=True)
class Bearing:
    bearing_id: int
    faulty: bool
    shaft_hz: float
    severity: float  # impact amplitude relative to the noise level (0 for healthy)
    noise_std: float
    spurious_rate: float  # sporadic non-periodic impacts per second


def make_fleet(rng: np.random.Generator, n_healthy: int, n_faulty: int) -> list[Bearing]:
    """Create a fleet of bearings, each with its own speed, noise level and fault severity."""
    fleet: list[Bearing] = []
    for i in range(n_healthy + n_faulty):
        faulty = i >= n_healthy
        fleet.append(
            Bearing(
                bearing_id=i,
                faulty=faulty,
                shaft_hz=float(rng.uniform(27.0, 31.0)),
                severity=float(rng.uniform(0.4, 2.0)) if faulty else 0.0,
                noise_std=float(rng.uniform(0.08, 0.25)),
                # one in three bearings (healthy or faulty) has loose, sporadic impacts
                spurious_rate=float(rng.uniform(6.0, 20.0)) if rng.random() < 0.33 else 0.0,
            )
        )
    return fleet


def _burst_kernel() -> np.ndarray:
    n = int(0.006 * FS)
    t = np.arange(n) / FS
    return np.exp(-t / RESONANCE_TAU) * np.sin(2 * np.pi * RESONANCE_HZ * t)


def simulate_window(bearing: Bearing, rng: np.random.Generator) -> np.ndarray:
    """Return one vibration window (acceleration, arbitrary g units)."""
    n = int(FS * WINDOW_S)
    t = np.arange(n) / FS
    phase = rng.uniform(0, 2 * np.pi, size=2)
    x = 0.25 * np.sin(2 * np.pi * bearing.shaft_hz * t + phase[0])
    x += 0.10 * np.sin(2 * np.pi * 2 * bearing.shaft_hz * t + phase[1])
    x += rng.normal(0.0, bearing.noise_std, n)

    impulses = np.zeros(n)
    if bearing.faulty:
        period = 1.0 / (ORDERS["bpfo"] * bearing.shaft_hz)
        k = int(WINDOW_S / period)
        times = (np.arange(k) + rng.uniform(0, 1)) * period
        times += np.cumsum(rng.normal(0.0, 0.01 * period, k))  # rolling-element slip
        amps = np.abs(bearing.severity * bearing.noise_std * 3.0 * (1 + 0.3 * rng.standard_normal(k)))
        idx = (times * FS).astype(int)
        keep = (idx >= 0) & (idx < n)
        np.add.at(impulses, idx[keep], amps[keep])

    if bearing.spurious_rate > 0:
        m = rng.poisson(bearing.spurious_rate * WINDOW_S)
        idx = rng.integers(0, n, m)
        amps = np.abs(bearing.noise_std * rng.uniform(4.0, 9.0, m))
        np.add.at(impulses, idx, amps)

    return x + np.convolve(impulses, _burst_kernel(), mode="full")[:n]
