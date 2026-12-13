"""Figures used in the README and the decision memo."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .simulate import ORDERS

COLORS = {"healthy": "#2563eb", "faulty": "#dc2626"}


def plot_envelope_spectra(healthy, faulty, shaft_hz_healthy, shaft_hz_faulty, path):
    """healthy / faulty are (freqs, spectrum) tuples."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (freqs, spec), shaft, label in [
        (axes[0], healthy, shaft_hz_healthy, "healthy"),
        (axes[1], faulty, shaft_hz_faulty, "faulty"),
    ]:
        m = (freqs >= 5) & (freqs <= 350)
        ax.plot(freqs[m], spec[m], color=COLORS[label], lw=1)
        for h in (1, 2, 3):
            ax.axvline(h * ORDERS["bpfo"] * shaft, color="#111827", ls="--", lw=0.9, alpha=0.7)
        ax.set_title(f"{label.capitalize()} bearing")
        ax.set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Envelope amplitude")
    axes[1].plot([], [], color="#111827", ls="--", lw=0.9, label="BPFO and harmonics")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Envelope spectrum: repeating impacts appear at the outer-race frequency", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cost_curve(panels, c_miss, c_fa, path):
    """panels: list of dicts with title, grid, val_costs, test_costs, chosen."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 3.9), squeeze=False)
    for ax, pnl in zip(axes[0], panels):
        ax.plot(pnl["grid"], pnl["val_costs"], color="#7c3aed", lw=2, label="validation (used to choose)")
        ax.plot(pnl["grid"], pnl["test_costs"], color="#f59e0b", lw=2, ls="--", label="held-out bearings")
        ax.axvline(pnl["chosen"], color="#111827", ls=":", lw=1.2)
        ax.set_title(f"{pnl['title']} (chosen = {pnl['chosen']:.2f})", fontsize=10)
        ax.set_xlabel("Alarm threshold on predicted fault probability")
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("Total cost (EUR)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle(f"Cost vs threshold (miss = {c_miss:,.0f} EUR, false alarm = {c_fa:,.0f} EUR)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(tn, fp, fn, tp, path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    mat = np.array([[tn, fp], [fn, tp]])
    ax.imshow(mat, cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=15,
                color="white" if v > mat.max() / 2 else "#111827")
    ax.set_xticks([0, 1], ["No alarm", "Alarm"])
    ax.set_yticks([0, 1], ["Healthy", "Faulty"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
