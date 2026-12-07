# ECE 4424 — Image Classification Robustness: Final Mechanism Study

This repository extends the October milestone pilot on scikit-learn handwritten digits. It is an offline experiment, not a camera application. Professor Jin's November feedback motivated a narrower focus on the relationship between model mechanisms and errors.

## Run on Windows, macOS or Linux

Use the existing `capstone4424` environment if available, or create a Python 3.11 environment. Keep `run_experiment.py` and `run_final_experiment.py` in the same folder. The first file is the original pilot and provides the HOG feature extraction function to the final study.

```bash
python -m pip install -r requirements.txt
python run_final_experiment.py
python verify_results.py
```

No GPU, external image downloads or camera are required. The final script writes to `final_results/`, leaving the milestone outputs separate. It replaces any previous final CSVs and figures. Save a copy of the included run before rerunning if you want to compare environments.

## Protocol

- `load_digits`: 1,797 grayscale images, each 8x8; intensities divided by 16, ten digit classes.
- Recreate the original stratified 80/20 split (seed 4424). Exclude the 360 images whose pilot test results were already examined. Run stratified five-fold cross-validation (seed 1207) on the original 1,437-image training pool. Each image is evaluated in exactly one fold, with 1,149 or 1,150 other images for training. This is an internal follow-up, not external validation; the pool previously served as pilot training data.
- Clean and corrupted copies use identical labels and evaluation images across models. Gaussian blur sigma = 0.45/0.85/1.25 pixels; clipped Gaussian noise standard deviation = 0.10/0.20/0.35; horizontal box-filter motion approximation length = 3/5/7 pixels. Motion blur is synthetic, not camera-acquired. Severity levels are ordinal within each corruption, not calibrated across types.
- HOG: bilinear resize 8x8 to 32x32, nine orientations, 8x8 cells, 2x2 blocks, L2-Hys normalization; feature standardization fitted only on fold training data; linear SVM C=0.1.
- RBF SVM: C=10; raw normalized pixels, pixelwise standardization, or standardization with minimum standard deviation 0.1 (floored scaling). Gamma uses `1/(64 * training feature variance)` for each configuration. A fixed sensitivity grid uses 0.1x, 1x and 10x this value. All settings reported, none selected using evaluation folds. Scaling and gamma interact; the intervention is not a claim that scaling alone explains every error.
- CNN: 16 and 32 convolution channels, 2x2 pooling, 64-unit hidden layer, ten logits; 38,282 trainable parameters; 25 epochs, Adam lr=0.002, batch size 64. Max-pooling, average-pooling, and augmentation variants use identical architecture size and matched per-fold initial seed and batch order. Augmentation uses 50% clean, 25% Gaussian blur and 25% Gaussian noise in expectation, with severity sampled from the three levels; no motion blur in training.
- Metrics: accuracy, macro-F1, dominant predicted class share, fold variation. Report mean and sample SD over five folds; these are descriptive, not confidence intervals, since training folds overlap. Timing is warmed-up CPU batch inference, including feature extraction, excluding training and disk I/O, with three repeats and median per fold. Hardware-specific; not deployment latency.

## Mechanism diagnostics

1. RBF SVM: compare training-space perturbation energy, fraction in nonconstant low-variance pixels (training SD < 0.1), maximum RBF kernel similarity to any support vector, and proportion predicted as the class obtained from intercept-only one-versus-one votes. The reported kernel statistic is the mean of fold medians. The intercept-only class was also checked against predictions for a far-away point in transformed feature space in all 15 default RBF models.
2. HOG: measure Sobel gradient magnitude and HOG cosine drift, and test whether drift ranks clean-correct examples that become incorrect after corruption (ROC AUC). This is an association, not a causal proof; motion blur is a counterexample to a simple universal drift explanation.
3. CNN: measure cosine drift before pooling, after pooling and in the 64-unit embedding; compare max and average pooling under matched training; compare clean-only training to corruption-aware augmentation. Motion is a held-out corruption *type* for augmentation, not an external dataset.

## Outputs

- `summary.csv` / `fold_metrics.csv`: model accuracy, macro-F1, prediction concentration and fold SD.
- `kernel_summary.csv` / `kernel_fold.csv`: SVM kernel and feature-scale diagnostics.
- `feature_summary.csv` / `feature_fold.csv` / `edge_summary.csv`: representation changes and gradient energy.
- `gamma_summary.csv` / `gamma_fold.csv`: full fixed sensitivity grid.
- `latency_summary.csv` / `latency_fold.csv`: CPU inference timing.
- `evaluation_indices.csv` and `predictions.csv`: image-level audit trail.
- `metadata.json`: settings, software, limitations.
- `figures/`: six figures generated from the measured results. In the kernel figure, the display floor is 1e-80; CSV values are unchanged.
- `run_log.txt` / `verification_log.txt`: execution and consistency checks.

## Scope and limitations

The final implementation is a complete, narrowed handwritten-digit study, not the full natural-photograph or pretrained-model benchmark initially considered. No ResNet/MobileNet, JPEG, real camera/weather or external data tests were performed. This is exploratory follow-up after observing the pilot, not a preregistered confirmatory trial. Same-size pooling comparisons do not establish that pooling alone explains all CNN robustness. A prospective independent evaluation would be needed to claim broader generalization. An engineer would need representative target-device images, failure review, and monitoring/re-evaluation before deployment; a reviewer should not rely on clean accuracy alone.

## References

- D. Hendrycks and T. Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019. https://arxiv.org/abs/1903.12261
- scikit-learn, `load_digits`. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- N. Dalal and B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR, 2005. https://doi.org/10.1109/CVPR.2005.177
- scikit-learn, SVM kernels. https://scikit-learn.org/stable/modules/svm.html#svm-kernels

## Contributions and AI assistance

David Dai's individual course project builds on his locally reproduced milestone. ChatGPT assisted with the final experimental design, Python implementation, execution in the assistant environment, figure creation, and consistency checks. The student must reproduce the final run, review results and code, and take responsibility for any submission. The included final results are from the assistant environment, not yet from the student's Windows computer.
