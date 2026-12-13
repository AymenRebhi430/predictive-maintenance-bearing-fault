# Alarm threshold decision memo (generated from simulated data)

**Recommendation:** raise a maintenance alarm when the predicted fault probability is at least **0.50**.

## Why this threshold
A missed failure costs 20,000 EUR and a false alarm costs 500 EUR, so a miss is 40 times
more expensive. The threshold was chosen to minimise total cost on validation windows from the training
bearings only; the held-out bearings were not used to choose it.

## Result on held-out bearings
| | Value |
|---|---|
| Catch rate | 97% |
| False-alarm rate | 0% |
| Missed failures (windows) | 2 |
| False alarms (windows) | 0 |
| Total cost | 40,000 EUR |

## Diagnosis
The envelope-spectrum energy rises most at the **BPFO** frequency (9.0x the healthy level),
which points to an **outer-race** fault.

## In plain language
The outer ring of a bearing stays fixed while the balls roll over it. If there is a damaged spot on that ring,
every ball hits it as it passes, creating a small repeating thump. The thumps arrive at a predictable rate set by
the shaft speed, and that rate is what the model looks for.

## Embedded budget
The tree has depth 1 and 3 nodes (budget: 15). It is exported as plain C in `reports/model_tree.h`.
