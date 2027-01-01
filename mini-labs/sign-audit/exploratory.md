# Additional diagnostics · 2027-01-01

Recorded during fitting and before opening the test labels for evaluation. The primary design, model weights, input transformations, temperature fitting and output metrics in experiment.md remain fixed.

From the same frozen predictions also count correct classifications per class, predictions lost and recovered after blur, and 15-bin reliability totals before and after scaling. These are descriptive diagnostics. Store only class and bin aggregates. Do not tune hyperparameters, threshold, label mapping or model selection on these data. Never claim the three seed evaluations are independent images. A blurred input is a synthetic stress condition, not another independent sample.
