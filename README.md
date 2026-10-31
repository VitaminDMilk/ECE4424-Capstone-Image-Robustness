# ECE 4424 Capstone — reproducible milestone pilot

**Status as of October 30, 2026:** An exploratory experiment on the scikit-learn/UCI optical-handwritten-digits subset. This is **not** the proposed natural-photograph evaluation and not a deployed system.

## What is included

- `run_experiment.py`: full program; uses real `sklearn.datasets.load_digits` images.
- `results/metrics.csv`: measured results for 4 model pipelines and 7 test conditions (clean, 3 blur levels, 3 Gaussian-noise levels).
- `results/metadata.json`: dataset size, train/test split, perturbation strengths, seeds and libraries.
- `results/run_log.txt`: training log and actual per-condition test metrics.
- `results/confusion_*.csv`: per-model severe-corruption confusion matrices.
- `figures/`: actual robustness plots and sample input images.
- `Milestone_Report_David_Dai.pdf`: 2-page NeurIPS-style manuscript (two-column; editable LaTeX source provided).
- `Milestone_Poster_David_Dai.pdf`: one-page course poster, with editable `.pptx`.
- `Poster_2_Minute_Script.txt`: timed narration.

## Run it yourself

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The script saves measurements in `results/` and charts in `figures/`. No camera, downloads, or GPU are required. Results were originally generated with Python 3.13, NumPy, SciPy, scikit-learn, scikit-image, Matplotlib and PyTorch on CPU. Tiny discrepancies across platforms are possible. The original run used random seed `4424`.

## Experimental design

- Dataset: 1,797 real 8×8 handwritten-digit images (10 classes) from scikit-learn's `load_digits` dataset, derived from the UCI optical digits collection.
- Split: fixed stratified 80% clean train / 20% held-out test (1,437/360).
- Three initial models: upsampled HOG + linear SVM, standardized raw-pixel RBF SVM, small CNN trained for 25 epochs.
- Diagnostic fourth model: unstandardized raw-pixel RBF SVM (added after observing scaled SVM collapse).
- Test: same 360 digit images under blur sigma 0.45/0.85/1.25, Gaussian noise std 0.10/0.20/0.35, or clean.
- Metrics: accuracy, macro-F1, confusion matrices; models trained on clean train data only.

**Interpretation guardrail:** This is a small exploratory pilot using synthetic perturbations. The raw-vs-scaled SVM ablation was motivated by test observations and is not a blind confirmatory test. It changes effective kernel geometry, not simply a single independent causal variable. The observations do not establish robustness on natural camera images. A future independent natural-image evaluation and controlled ablation are required.

## Sources

1. Hendrycks, D. & Dietterich, T. (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR. https://danhendrycks.com/robustness/
2. scikit-learn `load_digits` documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
3. Dalal, N. & Triggs, B. (2005), *Histograms of Oriented Gradients for Human Detection*, CVPR, DOI 10.1109/CVPR.2005.177.