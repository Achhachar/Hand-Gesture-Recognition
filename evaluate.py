import csv
import math
import os
import time
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from features import GESTURES, extract_features, load_dataset_matrices
from train import split_by_participant


def load_test_images(filepaths):
    images = []
    for path in filepaths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Unable to read test image: {path}")
        images.append(img)
    return images


def benchmark_model(model, test_images, feature_type, hog_params):
    predictions = []
    start_time = time.perf_counter()

    for img in test_images:
        feat = extract_features(img, feature_type=feature_type, hog_params=hog_params)
        pred = model.predict(feat.reshape(1, -1))[0]
        predictions.append(pred)

    total_time = time.perf_counter() - start_time
    avg_latency_ms = (total_time / len(test_images)) * 1000.0
    return np.array(predictions), avg_latency_ms


def compute_metrics(y_true, y_pred, avg_latency_ms):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "avg_latency_ms": avg_latency_ms,
    }


def save_confusion_matrix(y_true, y_pred, model_name, output_dir):
    cm = confusion_matrix(y_true, y_pred, labels=GESTURES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=GESTURES)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"cm_{model_name}.png"), dpi=150)
    plt.close(fig)


def save_misclassified_grid(
    test_images, y_true, y_pred, model_name, output_dir, max_samples=9
):
    error_indices = np.where(y_true != y_pred)[0]
    if len(error_indices) == 0:
        return

    selected = error_indices[:max_samples]
    cols = min(3, len(selected))
    rows = math.ceil(len(selected) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for ax, idx in zip(axes, selected):
        ax.imshow(test_images[idx], cmap="gray")
        ax.set_title(f"True: {y_true[idx]}\nPred: {y_pred[idx]}", fontsize=9)

    fig.suptitle(f"Misclassified Silhouettes - {model_name}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"errors_{model_name}.png"), dpi=150)
    plt.close(fig)


def save_comparison_csv(results, output_dir):
    csv_path = os.path.join(output_dir, "comparison_table.csv")
    fieldnames = [
        "model",
        "feature_type",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "avg_latency_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    return csv_path


def print_comparison_table(results):
    header = (
        f"{'Model':<16} | {'Features':<8} | {'Acc':>6} | "
        f"{'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'Time (ms)':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<16} | {r['feature_type']:<8} | "
            f"{r['accuracy']:6.4f} | {r['precision_macro']:6.4f} | "
            f"{r['recall_macro']:6.4f} | {r['f1_macro']:6.4f} | "
            f"{r['avg_latency_ms']:9.3f}"
        )
    print()


def run_evaluation(
    dataset_dir="dataset",
    models_path="models/all_models.joblib",
    output_dir="results/evaluation",
    train_participants=("participant_01", "participant_02"),
    test_participant="participant_03",
):
    os.makedirs(output_dir, exist_ok=True)
    bundle = joblib.load(models_path)
    trained_models = bundle["models"]
    hog_params = bundle["hog_params"]

    data = load_dataset_matrices(dataset_dir=dataset_dir, hog_params=hog_params)
    _, test_mask = split_by_participant(
        data["participants"],
        train_participants=train_participants,
        test_participant=test_participant,
    )

    y_test = data["y"][test_mask]
    test_filepaths = data["filepaths"][test_mask]
    test_images = load_test_images(test_filepaths)

    results = []
    for name, entry in trained_models.items():
        y_pred, avg_latency_ms = benchmark_model(
            entry["model"], test_images, entry["feature_type"], hog_params
        )
        metrics = compute_metrics(y_test, y_pred, avg_latency_ms)

        row = {
            "model": name,
            "feature_type": entry["feature_type"],
            **metrics,
        }
        results.append(row)

        save_confusion_matrix(y_test, y_pred, name, output_dir)
        save_misclassified_grid(test_images, y_test, y_pred, name, output_dir)

    print_comparison_table(results)
    csv_path = save_comparison_csv(results, output_dir)
    print(f"Evaluation artefacts saved to: {output_dir}")
    print(f"Summary table saved to: {csv_path}")


if __name__ == "__main__":
    run_evaluation()