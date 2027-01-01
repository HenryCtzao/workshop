# Paired robustness experiment · 2027-01-01

This plan precedes the new training runs. Earlier classroom experience includes the same digit collection with a different, randomized split. The official test set is a fixed benchmark here, not independently collected external data. This study is not preregistered.

## Questions

1. Does training on small horizontal shifts change accuracy on a two-pixel right shift? Primary estimate for each optimizer is the change in accuracy, in percentage points, between shifted training and ordinary training on the same shifted test images. Show the cost or benefit on unmodified images alongside it.
2. Secondary checks use a two-pixel left shift and a two-pixel downward shift. Report the fraction of originally correct predictions lost, newly corrected examples, accuracy and mean log loss. These probes do not simulate a production camera.
3. Confirm derivatives against central differences on a tiny double precision network away from ReLU kinks. Include a badly misclassified example comparing probability flooring with log-sum-exp. Validate the step formula and the final incomplete minibatch.

## Fixed design

* Use the [Keras MNIST archive](https://keras.io/api/datasets/mnist/). Check its [published SHA-256](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py). LeCun and Cortes, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Keep all images outside version control.
* Split only the 60,000 training images, with NumPy default_rng seed 20270101. Shuffle indices within each label in ascending label order. Take the first 1,200 per digit for training, the next 300 for validation and leave the rest unused. Audit exact pixel overlaps without changing the test set. Use the official 10,000 test images. For each transformation keep labels fixed and zero-fill the exposed border.
* Train 784 → 64 ReLU → 10 logits in float32, initial weights scaled by sqrt(2/fan-in), zero biases, pixels divided by 255. SGD at 0.1 and [Adam](https://arxiv.org/abs/1412.6980) at 0.001 with 0.9, 0.999, epsilon 1e−8. No regularization, schedule or hyperparameter search. Equal update counts do not imply equal compute time or individually optimal hyperparameters.
* Eight paired seeds 101–108. Each seed has independent initialization, shuffle and perturbation streams. Its four conditions share initialization and example order. The two augmented conditions share identical horizontal shifts sampled uniformly from −2, −1, 0, 1, 2 per training example per presentation. Use all 12,000 images per epoch with batches of 128 and one batch of 96. Always use epoch 12. Validation is descriptive. Persist no test predictions. Finish all 32 fits before evaluating any test images.
* Compute mean effects across the eight training seeds. For the primary contrast show the range across seeds, gains and losses and a 95% percentile interval from 2,000 paired resamples of the eight seeds using shared indices and RNG seed 8101. Report the number of distinct underlying images. The interval is conditional on this particular image collection. Repeated model evaluations do not create independent images. Do not pool optimizer conditions as extra seeds.
* The interactive demonstration uses seed 101 for a fixed example, chosen in advance. Its input comes from user drawing or synthetic strokes. It is separate from the metrics. No training decisions use the test results.
