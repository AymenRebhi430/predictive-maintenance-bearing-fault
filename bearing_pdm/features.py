"""Time-domain and envelope-spectrum features for bearing fault detection."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis

from .simulate import FS, ORDERS

TIME_FEATURES = ["rms", "kurtosis", "crest_factor"]
ENVELOPE_FEATURES = ["env_bpfo", "env_bpfi", "env_bsf", "env_ftf"]
ALL_FEATURES = TIME_FEATURES + ENVELOPE_FEATURES

BAND_HZ = (2_000.0, 4_500.0)  # band around the structural resonance
ENV_RANGE_HZ = (5.0, 600.0)  # envelope-spectrum range used for normalisation
N_HARMONICS = 3
REL_TOL = 0.02  # +/-2% around each fault frequency to tolerate speed error and slip
MIN_HALF_WIDTH_HZ = 1.5


def time_features(x: np.ndarray) -> dict[str, float]:
    """RMS, kurtosis (non-excess: Gaussian noise = 3) and crest factor."""
    rms = float(np.sqrt(np.mean(x**2)))
    return {
        "rms": rms,
        "kurtosis": float(kurtosis(x, fisher=False)),
        "crest_factor": float(np.max(np.abs(x)) / rms),
    }


def envelope_spectrum(x: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass around the resonance, take the Hilbert envelope and return its spectrum."""
    sos = butter(4, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env)) / len(env)
    freqs = np.fft.rfftfreq(len(env), 1.0 / fs)
    return freqs, spec


def envelope_features(x: np.ndarray, shaft_hz: float, fs: int = FS) -> dict[str, float]:
    """Share of envelope-spectrum energy at each fault frequency and its first harmonics."""
    freqs, spec = envelope_spectrum(x, fs)
    power = spec**2
    total = power[(freqs >= ENV_RANGE_HZ[0]) & (freqs <= ENV_RANGE_HZ[1])].sum()
    out = {}
    for name, order in ORDERS.items():
        f0 = order * shaft_hz
        energy = 0.0
        for h in range(1, N_HARMONICS + 1):
            centre = h * f0
            half = max(MIN_HALF_WIDTH_HZ, REL_TOL * centre)
            energy += power[(freqs >= centre - half) & (freqs <= centre + half)].sum()
        out[f"env_{name}"] = float(energy / total)
    return out


def extract_features(x: np.ndarray, shaft_hz: float) -> dict[str, float]:
    return {**time_features(x), **envelope_features(x, shaft_hz)}
