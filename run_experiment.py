
"""ECE 4424 capstone: reproducible handwritten-digit corruption pilot.

This is a *pilot* on 8x8 handwritten digits, not a natural-camera-image benchmark.
Models are trained on clean training images only; all corruption evaluations
use an untouched held-out test set. Requirements: numpy, scipy, sklearn,
scikit-image, matplotlib, torch.
"""

import csv
import json
import platform
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, zoom
import sklearn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from skimage.feature import hog
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RESULT = ROOT / "results"
FIG.mkdir(exist_ok=True)
RESULT.mkdir(exist_ok=True)
SEED = 4424
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def features_hog(images):
    """Resize 8x8 inputs identically before HOG extraction (no label information)."""
    out = []
    for x in images:
        enlarged = zoom(x, 4, order=1)
        out.append(hog(enlarged, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm="L2-Hys"))
    return np.asarray(out)


def apply_corruption(images, kind, severity):
    if kind == "clean":
        return images.copy()
    if kind == "blur":
        sigma = {1: 0.45, 2: 0.85, 3: 1.25}[severity]
        return np.stack([gaussian_filter(x, sigma=sigma) for x in images]).clip(0, 1)
    if kind == "noise":
        std = {1: 0.10, 2: 0.20, 3: 0.35}[severity]
        # Deterministic corruption common to all classifiers.
        rng = np.random.default_rng(SEED + 1000 * severity)
        return np.clip(images + rng.normal(0, std, size=images.shape), 0, 1)
    raise ValueError(f"unknown corruption: {kind}")


def evaluate_prediction(y_true, y_pred, model_name, kind, severity):
    return {
        "model": model_name,
        "corruption": kind,
        "severity": severity,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "correct": int((y_true == y_pred).sum()),
        "n_test": len(y_true),
    }


def main():
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)
    y = digits.target
    x_train, x_test, y_train, y_test = train_test_split(
        images, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # Classical baseline 1: gradient features + linear support vector machine.
    hog_clf = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=12000, random_state=SEED))
    hog_clf.fit(features_hog(x_train), y_train)

    # Classical baseline 2: standardized raw pixels + RBF SVM.
    pixel_clf = make_pipeline(StandardScaler(), SVC(C=10.0, kernel="rbf", gamma="scale"))
    pixel_clf.fit(x_train.reshape(len(x_train), -1), y_train)

    # Diagnostic ablation: omit pixelwise standardization, keeping the SVM
    # kernel, C and gamma policy identical; the resulting scale still changes.
    pixel_raw = SVC(C=10.0, kernel="rbf", gamma="scale")
    pixel_raw.fit(x_train.reshape(len(x_train), -1), y_train)

    # Neural comparator: small CNN, trained entirely on clean training images.
    model = TinyCNN()
    optim = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_func = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.from_numpy(x_train[:, None]), torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model.train()
    for epoch in range(25):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optim.zero_grad()
            loss = loss_func(model(batch_x), batch_y)
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * len(batch_x)
        if epoch in (0, 4, 9, 14, 19, 24):
            print(f"Epoch {epoch + 1:2d}/25 - train cross-entropy: {total_loss / len(ds):.4f}", flush=True)
    model.eval()

    def cnn_predict(samples):
        with torch.no_grad():
            return model(torch.from_numpy(samples[:, None].astype(np.float32))).argmax(1).numpy()

    classifiers = {
        "HOG + linear SVM": lambda x: hog_clf.predict(features_hog(x)),
        "Pixel RBF SVM": lambda x: pixel_clf.predict(x.reshape(len(x), -1)),
        "Tiny CNN": cnn_predict,
        "Pixel SVM (raw)": lambda x: pixel_raw.predict(x.reshape(len(x), -1)),
    }
    test_sets = [("clean", 0, x_test)]
    for corruption in ["blur", "noise"]:
        for severity in (1, 2, 3):
            test_sets.append((corruption, severity, apply_corruption(x_test, corruption, severity)))

    rows = []
    predictions = {}
    for corruption, severity, samples in test_sets:
        for name, predict in classifiers.items():
            predicted = predict(samples)
            predictions[(name, corruption, severity)] = predicted
            entry = evaluate_prediction(y_test, predicted, name, corruption, severity)
            rows.append(entry)
            print(f"{name:17s} {corruption:5s} L{severity} acc={entry['accuracy']:.3f} f1={entry['macro_f1']:.3f}", flush=True)

    with open(RESULT / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "dataset": "scikit-learn load_digits (UCI Optical Recognition of Handwritten Digits subset)",
        "all_samples": len(images), "train_samples": len(x_train),
        "test_samples": len(x_test), "split": "stratified random 80/20",
        "random_seed": SEED, "train_condition": "clean only",
        "image_shape": [8, 8],
        "model_names": list(classifiers),
        "corruptions": {"blur_sigma": [0.45, 0.85, 1.25], "noise_std": [0.10, 0.20, 0.35]},
        "noise_seed": "4424+1000*severity, same corrupted images for all models",
        "CNN_epochs": 25,
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
                     "torch": torch.__version__},
        "limitations": ["8x8 digits, not natural photographs", "synthetic corruption, not camera-acquired", "one train/test split and one CNN seed", "no augmentation or pretrained models yet", "raw-pixel SVM ablation explores preprocessing effects but does not isolate every kernel hyperparameter"],
    }
    with open(RESULT / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Main figure: accuracies under severity sweeps, actual held-out sample sizes.
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    styles = [("HOG + linear SVM", "o"), ("Pixel RBF SVM", "s"),
              ("Tiny CNN", "^"), ("Pixel SVM (raw)", "D")]
    for i, corruption in enumerate(["blur", "noise"]):
        for name, marker in styles:
            clean = next(r["accuracy"] for r in rows if r["model"] == name and r["corruption"] == "clean")
            series = [clean] + [next(r["accuracy"] for r in rows if r["model"] == name and r["corruption"] == corruption and r["severity"] == s) for s in (1, 2, 3)]
            ax[i].plot(range(4), np.array(series)*100, marker=marker, lw=2, markersize=6, label=name)
        ax[i].set_title("Gaussian blur" if corruption == "blur" else "Gaussian noise", fontweight="bold")
        ax[i].set_xlabel("Corruption severity (0 = clean)")
        ax[i].set_xticks([0, 1, 2, 3])
        ax[i].grid(alpha=0.22)
    ax[0].set_ylabel("Held-out accuracy (%)")
    ax[0].set_ylim(0, 105)
    ax[1].legend(fontsize=8.5, loc="center left")
    fig.suptitle("Pilot: clean-trained classifiers on 8×8 handwritten digits (n = 360 test images)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(FIG / "robustness_curves.png", dpi=210, bbox_inches="tight")
    plt.close(fig)

    # Concrete input examples, not staged photos.
    fig, axs = plt.subplots(2, 4, figsize=(8, 4.4))
    for r, idx in enumerate([0, 10]):
        sets = [("Clean", x_test[idx]), ("Blur L1", apply_corruption(x_test[[idx]], "blur", 1)[0]),
                ("Blur L3", apply_corruption(x_test[[idx]], "blur", 3)[0]),
                ("Noise L3", apply_corruption(x_test[[idx]], "noise", 3)[0])]
        for c, (title, image) in enumerate(sets):
            axs[r, c].imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axs[r, c].set_title(f"{title} (true: {y_test[idx]})", fontsize=9)
            axs[r, c].axis("off")
    fig.suptitle("Examples of the evaluation images (8×8 pixels)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "image_examples.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    for name in classifiers:
        for corruption in ["blur", "noise"]:
            labels = predictions[(name, corruption, 3)]
            conf = confusion_matrix(y_test, labels, labels=np.arange(10))
            np.savetxt(RESULT / f"confusion_{name.lower().replace(' ', '_').replace('+', 'plus')}_{corruption}.csv", conf, delimiter=",", fmt="%d")

    # Diagnostic panel: identical SVM kernel and C with/without feature scaling.
    fig, ax = plt.subplots(figsize=(7.3, 3.6))
    labels = ["Clean", "Blur L3", "Noise L3"]
    positions = np.arange(3)
    for offset, name in [(-.17, "Pixel RBF SVM"), (.17, "Pixel SVM (raw)")]:
        val = [next(r["accuracy"]*100 for r in rows if r["model"] == name and
                    r["corruption"] == cor and r["severity"] == sev)
               for cor, sev in [("clean", 0), ("blur", 3), ("noise", 3)]]
        ax.bar(positions + offset, val, width=.33, label=name)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Diagnostic ablation: pixel scaling changes failure behavior", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(FIG / "scaling_ablation.png", dpi=210, bbox_inches="tight")
    plt.close(fig)

    # Count which digit each model predicts under the hardest conditions.
    count_rows = []
    for corruption in ["blur", "noise"]:
        for name in classifiers:
            pred = predictions[(name, corruption, 3)]
            counts = np.bincount(pred, minlength=10)
            for digit in range(10):
                count_rows.append({"model": name, "corruption": corruption,
                                   "severity": 3, "predicted_digit": digit,
                                   "count": int(counts[digit])})

    with open(RESULT / "prediction_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(count_rows[0]))
        writer.writeheader()
        writer.writerows(count_rows)

    # Compare predicted digit distributions with the true label counts.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    true_counts = np.bincount(y_test, minlength=10)
    digits_x = np.arange(10)
    for ax, corruption in zip(axs, ["blur", "noise"]):
        ax.plot(digits_x, true_counts, "k--o", linewidth=1.6,
                label="True labels")
        for name, marker in styles:
            pred = predictions[(name, corruption, 3)]
            counts = np.bincount(pred, minlength=10)
            ax.plot(digits_x, counts, marker=marker, linewidth=1.6,
                    label=name)
        ax.set_title(f"{corruption.title()} L3 prediction counts")
        ax.set_xlabel("Predicted digit")
        ax.set_xticks(digits_x)
        ax.grid(alpha=0.2)
    axs[0].set_ylabel("Number of test images")
    axs[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "prediction_distributions.png", dpi=210, bbox_inches="tight")
    plt.close(fig)

    # Show actual severe-blur mistakes, alongside other models' predictions.
    scaled_pred = predictions[("Pixel RBF SVM", "blur", 3)]
    raw_pred = predictions[("Pixel SVM (raw)", "blur", 3)]
    cnn_pred = predictions[("Tiny CNN", "blur", 3)]
    matches = np.flatnonzero((scaled_pred != y_test) & (cnn_pred == y_test))
    selected = matches[:8]
    if len(selected):
        fig, axs = plt.subplots(2, 4, figsize=(11, 7.4))
        blurry = apply_corruption(x_test, "blur", 3)
        for ax, idx in zip(axs.flat, selected):
            ax.imshow(blurry[idx], cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_title(f"True {y_test[idx]} | scaled {scaled_pred[idx]}\n"
                         f"raw {raw_pred[idx]} | CNN {cnn_pred[idx]}", fontsize=9, pad=8)
            ax.axis("off")
        for ax in list(axs.flat)[len(selected):]:
            ax.axis("off")
        fig.suptitle("Severe-blur examples: scaled pixel SVM wrong, CNN correct",
                     fontweight="bold")
        fig.subplots_adjust(top=0.85, bottom=0.08, hspace=0.75, wspace=0.18)
        fig.savefig(FIG / "failure_examples.png", dpi=210, bbox_inches="tight")
        plt.close(fig)

    print("=== Failure diagnosis: predicted class counts at severity 3 ===")
    for corruption in ["blur", "noise"]:
        for name in classifiers:
            pred = predictions[(name, corruption, 3)]
            counts = np.bincount(pred, minlength=10)
            common_digit = int(np.argmax(counts))
            print(f"{name:17s} {corruption:5s} L3: "
                  f"digit {common_digit} predicted {counts[common_digit]}/{len(pred)} times")

    # Main contrast: difference in accuracy decline under each severe corruption.
    print("=== Summary ===")
    for name in classifiers:
        clean = next(r["accuracy"] for r in rows if r["model"] == name and r["corruption"] == "clean")
        b = next(r["accuracy"] for r in rows if r["model"] == name and r["corruption"] == "blur" and r["severity"] == 3)
        n = next(r["accuracy"] for r in rows if r["model"] == name and r["corruption"] == "noise" and r["severity"] == 3)
        print(f"{name}: clean={clean:.3%}; blur_L3={b:.3%} (drop {(clean-b)*100:.1f} pp); noise_L3={n:.3%} (drop {(clean-n)*100:.1f} pp)")


if __name__ == "__main__":
    main()
