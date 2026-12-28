# TerraBEV Evaluation Protocol

## Scene-Grouped Splits

The E01 baseline documents the following seed-based partition:

- Seeds 0–2: training
- Seed 3: validation
- Seed 4: test

## Validation

Use validation data for model selection, hyperparameter tuning
and configuration comparison.

## Test Evaluation

Test evaluation should be performed only after the experimental
configuration has been selected and frozen.

The GitHub notebook copies default to RUN_TEST=False.

## Reused Benchmark

E08 and E09 identify seed 4 as a reused benchmark.

These results should not be described as a fresh independent
blind-test evaluation.

## Missing Experiment

E04 is referenced in the comparison workflow but its notebook
is not included in the current repository snapshot.

The corresponding input or result dependency must be supplied
before claiming complete reproduction of the comparison.

## Runtime Comparisons

Timing measurements from different experiments may use different
processing scopes.

In particular, the E02 BEV-generation timing proxy should not
be treated as a direct end-to-end deployment benchmark.

Kaggle notebook runtimes should not be presented as hardware
deployment results.
