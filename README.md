# ⚙️ Predictive Maintenance: Bearing Fault Detection

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-6%20passing-brightgreen)
![ProoV](https://img.shields.io/badge/ProoV%20evaluation-78%2F100%20passed-6D28D9)
![License](https://img.shields.io/badge/License-MIT-green)

A compact, auditable pipeline that turns raw vibration signals into a **maintenance alarm**: physics-based features, a leakage-aware evaluation, a cost-based alarm threshold, and a decision tree small enough to run on a microcontroller (exported as plain C).

> **About this repository.** I completed this project as the *Predictive Maintenance: Industrial ML for Fault Detection* assessment on ProoV and passed with **78/100**. I no longer have my original submission code, so this repo is a **clean reconstruction** of the same workflow on **simulated** vibration data, and it also addresses the points the evaluation flagged (see below). All numbers in this README come from running the code in this repo, not from the original submission.

## ProoV evaluation (September 2026)

| Criterion | Weight | Score |
|---|---|---|
| Feature engineering | 25% | 72 |
| Held-out evaluation | 25% | 84 |
| Cost-based threshold decision + memo | 25% | 88 |
| Compact model + embedded-budget justification | 15% | 58 |
| Plain-language explanation | 10% | 92 |
| **Final** | | **78 / 100, passed** |

The full report is in [`docs/proov_evaluation_report.pdf`](docs/proov_evaluation_report.pdf).

**What the evaluators asked me to improve, and where it is addressed here**

| Feedback | Addressed in |
|---|---|
| No visible envelope-spectrum features around BPFO / BPFI / BSF / FTF | [`bearing_pdm/features.py`](bearing_pdm/features.py) |
| Confusion matrix not shown | `docs/images/confusion_matrix.png`, counts in `reports/results.json` |
| Tree depth and node count not auditable against the embedded budget | printed by the pipeline, stored in `reports/results.json`, checked against a 15-node budget |
| Classifier training step incomplete | `run_pipeline.py` trains and evaluates end to end, with tests |

## How it works

```mermaid
flowchart LR
    A[Vibration window<br/>12 kHz, 1 s] --> B[Time-domain features<br/>RMS, kurtosis, crest factor]
    A --> C[Band-pass + Hilbert envelope<br/>envelope spectrum]
    C --> D[Energy at BPFO, BPFI, BSF, FTF<br/>and harmonics]
    B --> E[Compact decision tree<br/>trained on training bearings only]
    D --> E
    E --> F[Fault probability]
    F --> G{Cost-based<br/>threshold}
    G --> H[Alarm / no alarm]
    E --> I[Export as C<br/>for a microcontroller]
```

1. **Simulation** ([`simulate.py`](bearing_pdm/simulate.py)): shaft harmonics plus noise; faulty bearings add resonance bursts repeating at the outer-race frequency (BPFO). Some healthy bearings have sporadic, non-periodic impacts, which raise kurtosis without being a fault.
2. **Features** ([`features.py`](bearing_pdm/features.py)): RMS, kurtosis and crest factor, plus the share of envelope-spectrum energy at each bearing fault frequency and its first two harmonics.
3. **Leakage-aware validation** ([`model.py`](bearing_pdm/model.py)): all splits are **by bearing**, never by window. Windows from the same bearing are nearly identical, so a random window split would overstate performance.
4. **Cost-based threshold** ([`costs.py`](bearing_pdm/costs.py)): the alarm threshold minimises total cost (a missed failure costs 20,000 EUR, a false alarm 500 EUR) on out-of-fold training predictions. The held-out bearings never influence it.
5. **Embedded export** ([`model.py`](bearing_pdm/model.py)): the tree becomes a dependency-free C function. I verified that it compiles and matches the Python model's output exactly.

![Envelope spectrum](docs/images/envelope_spectrum.png)

## Results (simulated data)

Held-out evaluation on 30 bearings never seen in training (300 windows: 240 healthy, 60 faulty), seed 7:

| Model | Catch rate | False-alarm rate | Misses | False alarms | Total cost | Tree nodes |
|---|---|---|---|---|---|---|
| **Time + envelope features** | 96.7% | 0.0% | 2 | 0 | 40,000 EUR | 3 |
| Time-domain features only | 70.0% | 72.5% | 18 | 174 | 447,000 EUR | 13 |
| Alarm on everything (baseline) | 100% | 100% | 0 | 240 | 120,000 EUR | – |
| Never alarm (baseline) | 0% | 0% | 60 | 0 | 1,200,000 EUR | – |

![Confusion matrix](docs/images/confusion_matrix.png)

**Is it robust?** One split can be lucky, so the whole experiment is repeated over 10 seeds:

| Metric (mean ± std over 10 seeds) | Value |
|---|---|
| Catch rate | 96.0% ± 6.2% |
| False-alarm rate | 0.4% ± 0.9% |
| Total cost, time + envelope | 48,450 ± 74,639 EUR |
| Total cost, time-domain only | 239,700 ± 169,689 EUR |
| Seeds where envelope features beat time-domain only | 90% |
| Seeds where the model beats both naive baselines | 80% |

**Takeaways**

- Kurtosis and RMS alone are not enough: sporadic impacts in healthy bearings mimic a fault, so the time-domain-only model is little better than alarming on everything.
- The envelope energy at **BPFO** is about **9×** higher on faulty bearings than healthy ones, which points to an **outer-race** fault. BPFI, BSF and FTF stay near healthy levels.
- The cost asymmetry matters: with misses 40× more expensive than false alarms, the cheapest policy leans strongly towards alarming.

![Cost vs threshold](docs/images/cost_curve.png)

A generated decision memo (threshold, justification, diagnosis and a plain-language explanation for a non-expert) is written to [`reports/decision_memo.md`](reports/decision_memo.md).

## Run it

```bash
git clone https://github.com/AymenRebhi430/predictive-maintenance-bearing-fault.git
cd predictive-maintenance-bearing-fault
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py --seed 7  # about 1 minute, writes figures and reports
pytest                           # 6 tests
```

Useful options: `--max-depth`, `--c-miss`, `--c-false-alarm`, `--repeats`, `--n-healthy`, `--n-faulty`.

### Embedded output

```c
float fault_probability(const float f[N_FEATURES]) {
    if (f[F_ENV_BPFO] <= 0.108996f) {
        return 0.0000f;
    } else {
        return 1.0000f;
    }
}
```

The generated header is in [`reports/model_tree.h`](reports/model_tree.h): no allocations, no libraries, one comparison.

## Repository layout

```
.
├── bearing_pdm/
│   ├── simulate.py     # synthetic vibration generator
│   ├── features.py     # time-domain and envelope-spectrum features
│   ├── model.py        # compact tree, bearing-grouped CV, C export
│   ├── costs.py        # confusion counts, cost-based threshold
│   └── plots.py        # figures
├── tests/              # unit tests
├── docs/               # ProoV report and figures
├── reports/            # generated results, memo and C header
├── run_pipeline.py     # end-to-end entry point
└── requirements.txt
```

## Limitations

- **The data is simulated.** Results show the method works as designed, not how it performs on real machines. Real signals add load changes, other faults and sensor effects. The next step is to run the same code on a public bearing dataset such as CWRU.
- Simulation settings (fault prevalence 20%, severity range, noise levels) are my choices, and the results depend on them.
- The cost is counted per window, and the decision is made per window rather than per bearing.
- With 3 nodes, the model's probabilities take only two values, so the cost-based threshold has little room to matter for the headline model (see the left panel above). It matters for deeper trees like the time-domain-only one.
- The test set has 30 bearings, so single-split numbers carry real uncertainty, which is why the 10-seed table is included.

## License

MIT, see [LICENSE](LICENSE).
