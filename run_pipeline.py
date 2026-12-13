"""End-to-end pipeline: simulate -> features -> compact tree -> cost-based threshold -> report.

    python run_pipeline.py --seed 7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bearing_pdm.costs import choose_threshold, confusion_counts, expected_cost, rates
from bearing_pdm.features import ALL_FEATURES, TIME_FEATURES, envelope_spectrum, extract_features
from bearing_pdm.model import fit_tree, fault_proba, out_of_fold_proba, tree_size, tree_to_c
from bearing_pdm.plots import plot_confusion, plot_cost_curve, plot_envelope_spectra
from bearing_pdm.simulate import make_fleet, simulate_window

EMBEDDED_NODE_BUDGET = 15  # example budget for a small microcontroller


def build_dataset(seed: int, n_healthy: int, n_faulty: int, windows: int):
    rng = np.random.default_rng(seed)
    fleet = make_fleet(rng, n_healthy, n_faulty)
    rows, signals = [], {}
    for b in fleet:
        for w in range(windows):
            x = simulate_window(b, rng)
            if w == 0:
                signals[b.bearing_id] = x
            rows.append({"bearing_id": b.bearing_id, "fault": int(b.faulty), **extract_features(x, b.shaft_hz)})
    return fleet, pd.DataFrame(rows), signals


def run_experiment(df, train_ids, test_ids, features, max_depth, c_miss, c_fa, seed):
    train, test = df[df.bearing_id.isin(train_ids)], df[df.bearing_id.isin(test_ids)]
    Xtr, ytr, gtr = train[features].to_numpy(), train.fault.to_numpy(), train.bearing_id.to_numpy()
    oof = out_of_fold_proba(Xtr, ytr, gtr, max_depth, seed=seed)
    threshold, grid, costs = choose_threshold(ytr, oof, c_miss, c_fa)  # chosen WITHOUT touching test data
    tree = fit_tree(Xtr, ytr, max_depth, seed)
    pred = fault_proba(tree, test[features].to_numpy()) >= threshold
    tn, fp, fn, tp = confusion_counts(test.fault.to_numpy(), pred)
    test_costs = np.array([expected_cost(test.fault.to_numpy(), fault_proba(tree, test[features].to_numpy()), t, c_miss, c_fa)
                           for t in grid])
    return {"tree": tree, "test_costs": test_costs, "threshold": threshold, "grid": grid, "costs": costs,
            "confusion": (tn, fp, fn, tp), **rates(test.fault.to_numpy(), pred),
            "test_cost": fn * c_miss + fp * c_fa, "size": tree_size(tree)}


def evaluate_seed(seed: int, a):
    """Simulate a fleet, split it BY BEARING, and evaluate both feature sets plus naive baselines."""
    fleet, df, signals = build_dataset(seed, a.n_healthy, a.n_faulty, a.windows)
    labels = {b.bearing_id: int(b.faulty) for b in fleet}
    ids = np.array(sorted(labels))
    train_ids, test_ids = train_test_split(ids, test_size=0.3, random_state=seed,
                                           stratify=[labels[i] for i in ids])
    assert not set(train_ids) & set(test_ids), "bearing leakage between train and test"
    common = dict(df=df, train_ids=train_ids, test_ids=test_ids, max_depth=a.max_depth,
                  c_miss=a.c_miss, c_fa=a.c_false_alarm, seed=seed)
    full = run_experiment(features=ALL_FEATURES, **common)
    time_only = run_experiment(features=TIME_FEATURES, **common)
    test = df[df.bearing_id.isin(test_ids)]
    baselines = {"alarm_on_everything_cost": int((test.fault == 0).sum() * a.c_false_alarm),
                 "never_alarm_cost": int((test.fault == 1).sum() * a.c_miss)}
    return fleet, df, signals, train_ids, test_ids, full, time_only, baselines


def run_repeats(a) -> dict:
    """Repeat the whole experiment over many seeds so conclusions do not hinge on one split."""
    rows = []
    for seed in range(a.seed, a.seed + a.repeats):
        *_, full, time_only, base = evaluate_seed(seed, a)
        rows.append({"catch_rate": full["catch_rate"], "false_alarm_rate": full["false_alarm_rate"],
                     "cost_full": full["test_cost"], "cost_time_only": time_only["test_cost"],
                     "cost_alarm_all": base["alarm_on_everything_cost"],
                     "cost_never_alarm": base["never_alarm_cost"], "nodes": full["size"]["nodes"]})
    d = pd.DataFrame(rows)
    out = {"repeats": a.repeats}
    for c in d.columns:
        out[c] = {"mean": round(float(d[c].mean()), 3), "std": round(float(d[c].std()), 3)}
    out["share_of_seeds_full_model_beats_time_only"] = round(float((d.cost_full < d.cost_time_only).mean()), 2)
    out["share_of_seeds_full_model_beats_both_baselines"] = round(float(
        ((d.cost_full < d.cost_alarm_all) & (d.cost_full < d.cost_never_alarm)).mean()), 2)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--n-healthy", type=int, default=80)
    p.add_argument("--n-faulty", type=int, default=20)
    p.add_argument("--windows", type=int, default=10)
    p.add_argument("--c-miss", type=float, default=20_000, help="cost of a missed failure (EUR)")
    p.add_argument("--c-false-alarm", type=float, default=500, help="cost of a false alarm (EUR)")
    p.add_argument("--repeats", type=int, default=10, help="seeds for the robustness check")
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args()

    fleet, df, signals, train_ids, test_ids, full, time_only, baselines = evaluate_seed(a.seed, a)

    # figures
    img = a.out / "docs" / "images"
    img.mkdir(parents=True, exist_ok=True)
    healthy_b = next(b for b in fleet if not b.faulty and b.spurious_rate > 0)
    faulty_b = max((b for b in fleet if b.faulty), key=lambda b: b.severity)
    plot_envelope_spectra(envelope_spectrum(signals[healthy_b.bearing_id]),
                          envelope_spectrum(signals[faulty_b.bearing_id]),
                          healthy_b.shaft_hz, faulty_b.shaft_hz, img / "envelope_spectrum.png")
    plot_cost_curve([
        {"title": "Time + envelope features", "grid": full["grid"], "val_costs": full["costs"],
         "test_costs": full["test_costs"], "chosen": full["threshold"]},
        {"title": "Time-domain features only", "grid": time_only["grid"], "val_costs": time_only["costs"],
         "test_costs": time_only["test_costs"], "chosen": time_only["threshold"]},
    ], a.c_miss, a.c_false_alarm, img / "cost_curve.png")
    plot_confusion(*full["confusion"], img / "confusion_matrix.png",
                   f"Held-out bearings (threshold {full['threshold']:.2f})")

    # artefacts
    rep = a.out / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "model_tree.h").write_text(tree_to_c(full["tree"], ALL_FEATURES))
    test = df[df.bearing_id.isin(test_ids)]
    means = test.groupby("fault")[[c for c in ALL_FEATURES if c.startswith("env_")]].mean()
    lift = (means.loc[1] / means.loc[0]).sort_values(ascending=False)
    top_env = lift.index[0].replace("env_", "").upper()
    tn, fp, fn, tp = full["confusion"]

    def summary(r):
        t = r["confusion"]
        return {"threshold": r["threshold"], "catch_rate": r["catch_rate"],
                "false_alarm_rate": r["false_alarm_rate"], "misses": t[2], "false_alarms": t[1],
                "test_cost_eur": r["test_cost"], **r["size"]}

    results = {"seed": a.seed, "train_bearings": len(train_ids), "test_bearings": len(test_ids),
               "test_windows": int(len(test)), "node_budget": EMBEDDED_NODE_BUDGET,
               "time_and_envelope_features": summary(full), "time_domain_only": summary(time_only),
               "baselines_on_primary_seed": baselines, "fault_frequency_lift": lift.round(2).to_dict(),
               "robustness": run_repeats(a)}
    (rep / "results.json").write_text(json.dumps(results, indent=2))

    memo = f"""# Alarm threshold decision memo (generated from simulated data)

**Recommendation:** raise a maintenance alarm when the predicted fault probability is at least **{full['threshold']:.2f}**.

## Why this threshold
A missed failure costs {a.c_miss:,.0f} EUR and a false alarm costs {a.c_false_alarm:,.0f} EUR, so a miss is {a.c_miss / a.c_false_alarm:.0f} times
more expensive. The threshold was chosen to minimise total cost on validation windows from the training
bearings only; the held-out bearings were not used to choose it.

## Result on held-out bearings
| | Value |
|---|---|
| Catch rate | {full['catch_rate']:.0%} |
| False-alarm rate | {full['false_alarm_rate']:.0%} |
| Missed failures (windows) | {fn} |
| False alarms (windows) | {fp} |
| Total cost | {full['test_cost']:,.0f} EUR |

## Diagnosis
The envelope-spectrum energy rises most at the **{top_env}** frequency ({lift.iloc[0]:.1f}x the healthy level),
which points to an **outer-race** fault.

## In plain language
The outer ring of a bearing stays fixed while the balls roll over it. If there is a damaged spot on that ring,
every ball hits it as it passes, creating a small repeating thump. The thumps arrive at a predictable rate set by
the shaft speed, and that rate is what the model looks for.

## Embedded budget
The tree has depth {full['size']['depth']} and {full['size']['nodes']} nodes (budget: {EMBEDDED_NODE_BUDGET}). It is exported as plain C in `reports/model_tree.h`.
"""
    (rep / "decision_memo.md").write_text(memo)

    pd.set_option("display.width", 120)
    print(f"Bearings: {len(train_ids)} train / {len(test_ids)} held-out  (windows held-out: {len(test)})")
    print(pd.DataFrame({"time + envelope": summary(full), "time-domain only": summary(time_only)}).round(3))
    print("\nBaselines (cost on held-out bearings):", baselines)
    print("Robustness over seeds:", json.dumps(results["robustness"], indent=2))
    print(f"\nFault-frequency lift (faulty/healthy): {lift.round(2).to_dict()}")


if __name__ == "__main__":
    main()
