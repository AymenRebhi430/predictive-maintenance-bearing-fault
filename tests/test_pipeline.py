import numpy as np

from bearing_pdm.costs import choose_threshold, confusion_counts
from bearing_pdm.features import envelope_features, time_features
from bearing_pdm.model import fit_tree, tree_to_c
from bearing_pdm.simulate import FS, Bearing, simulate_window


def test_rms_of_sine_is_amplitude_over_root_two():
    t = np.arange(FS) / FS
    assert abs(time_features(np.sin(2 * np.pi * 50 * t))["rms"] - 1 / np.sqrt(2)) < 1e-3


def test_gaussian_noise_has_kurtosis_near_three():
    x = np.random.default_rng(0).normal(size=200_000)
    assert abs(time_features(x)["kurtosis"] - 3.0) < 0.1


def _bearing(faulty):
    return Bearing(0, faulty, 29.5, 1.5 if faulty else 0.0, 0.12, 0.0)


def test_bpfo_envelope_energy_is_higher_for_faulty_bearing():
    rng = np.random.default_rng(1)
    healthy = envelope_features(simulate_window(_bearing(False), rng), 29.5)["env_bpfo"]
    faulty = envelope_features(simulate_window(_bearing(True), rng), 29.5)["env_bpfo"]
    assert faulty > 3 * healthy


def test_costly_misses_push_threshold_down():
    y = np.array([0] * 50 + [1] * 50)
    proba = np.clip(np.r_[np.random.default_rng(2).normal(0.3, 0.15, 50),
                          np.random.default_rng(3).normal(0.7, 0.15, 50)], 0, 1)
    cheap, *_ = choose_threshold(y, proba, c_miss=1, c_false_alarm=1)
    costly, *_ = choose_threshold(y, proba, c_miss=100, c_false_alarm=1)
    assert costly < cheap


def test_confusion_counts():
    assert confusion_counts([0, 0, 1, 1], [0, 1, 0, 1]) == (1, 1, 1, 1)


def test_c_export_contains_every_split_threshold():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] > 0.2).astype(int)
    tree = fit_tree(X, y, max_depth=1)
    code = tree_to_c(tree, ["a", "b"])
    assert "float fault_probability" in code and f"{tree.tree_.threshold[0]:.6f}f" in code
