"""
ANN pattern classification for osteoporosis risk.

Reproducible implementation for the Varendra University CSE 4101
Artificial Intelligence assignment.

Expected project structure:
    data/osteoporosis.csv
    src/ann_osteoporosis.py

The script performs preprocessing, architecture selection, final
training, independent testing, and generates all paper figures.
"""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "osteoporosis.csv"
FIGURE_DIR = ROOT / "Figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, prob),
    }


def make_model(hidden_layers):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=SEED,
    )


def train_for_epochs(X, y, hidden_layers, epochs):
    model = make_model(hidden_layers)
    for _ in range(epochs):
        model.partial_fit(X, y, classes=np.array([0, 1]))
    return model


def save_basic_figures(data):
    plt.figure(figsize=(6.0, 3.6))
    plt.hist(data["Age"], bins=15, edgecolor="black")
    plt.xlabel("Age")
    plt.ylabel("Frequency")
    plt.title("Age Distribution")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "age_distribution.png", dpi=220, bbox_inches="tight")
    plt.close()

    counts = data["Osteoporosis"].value_counts().sort_index()
    plt.figure(figsize=(5.0, 3.5))
    plt.bar(
        ["0", "1"],
        [counts.get(0, 0), counts.get(1, 0)],
        edgecolor="black",
    )
    plt.xlabel("Osteoporosis Class")
    plt.ylabel("Number of Samples")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_architecture_figure(hidden_layers):
    layers = [29, *hidden_layers, 1]
    labels = ["Input\n29"] + [f"Hidden\n{n}" for n in hidden_layers] + ["Output\n1"]

    plt.figure(figsize=(8.0, 3.8))
    for i, count in enumerate(layers):
        ys = np.linspace(0.2, 0.8, min(count, 8))
        for y in ys:
            plt.scatter(i, y, s=160, facecolors="white", edgecolors="black", zorder=3)
        if i < len(layers) - 1:
            next_ys = np.linspace(0.2, 0.8, min(layers[i + 1], 8))
            for y1 in ys:
                for y2 in next_ys:
                    plt.plot([i, i + 1], [y1, y2], linewidth=0.5, zorder=1)
        plt.text(i, 0.05, labels[i], ha="center", va="top")

    plt.xlim(-0.4, len(layers) - 0.6)
    plt.ylim(0, 1)
    plt.xticks([])
    plt.yticks([])
    plt.title("Selected ANN Architecture")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_preprocessing_figure():
    steps = [
        "Raw CSV\n1958 records",
        "Drop ID\nmap blanks to None",
        "Stratified split\n70/15/15",
        "Encode + scale\nfit on training only",
        "ANN training\nvalidation selection",
        "Independent test\nevaluation",
    ]
    plt.figure(figsize=(12, 2.7))
    for i, step in enumerate(steps):
        plt.text(
            i,
            0.5,
            step,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="black"),
        )
        if i < len(steps) - 1:
            plt.annotate(
                "",
                xy=(i + 0.65, 0.5),
                xytext=(i + 0.35, 0.5),
                arrowprops=dict(arrowstyle="->", linewidth=1.2),
            )
    plt.xlim(-0.6, len(steps) - 0.4)
    plt.ylim(0, 1)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "preprocessing_flow.png", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download the public dataset and "
            "save it as data/osteoporosis.csv."
        )

    data = pd.read_csv(DATA_PATH)

    for column in ["Alcohol Consumption", "Medical Conditions", "Medications"]:
        data[column] = data[column].fillna("None")

    save_basic_figures(data)
    save_preprocessing_figure()

    X = data.drop(columns=["Osteoporosis", "Id"])
    y = data["Osteoporosis"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    numeric_features = ["Age"]
    categorical_features = [
        column for column in X.columns if column not in numeric_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)

    architectures = [(8,), (16, 8), (32, 16), (64, 32)]
    selection = []
    histories = {}

    for hidden_layers in architectures:
        model = make_model(hidden_layers)
        training_losses = []
        validation_losses = []

        for _ in range(100):
            model.partial_fit(X_train_p, y_train, classes=np.array([0, 1]))
            training_losses.append(model.loss_)
            validation_probability = model.predict_proba(X_val_p)[:, 1]
            validation_losses.append(log_loss(y_val, validation_probability))

        best_epoch = int(np.argmin(validation_losses)) + 1
        selected_model = train_for_epochs(
            X_train_p, y_train, hidden_layers, best_epoch
        )
        metrics = evaluate(selected_model, X_val_p, y_val)

        selection.append(
            {
                "architecture": "-".join(map(str, hidden_layers)),
                "best_epoch": best_epoch,
                **metrics,
            }
        )
        histories[hidden_layers] = {
            "training_loss": training_losses,
            "validation_loss": validation_losses,
        }

    selection_df = pd.DataFrame(selection)
    selected_row = selection_df.sort_values(
        ["accuracy", "f1", "auc"], ascending=False
    ).iloc[0]
    hidden_layers = tuple(
        int(value) for value in selected_row["architecture"].split("-")
    )
    best_epoch = int(selected_row["best_epoch"])

    history = histories[hidden_layers]
    plt.figure(figsize=(6.0, 3.8))
    plt.plot(history["training_loss"], label="Training loss")
    plt.plot(history["validation_loss"], label="Validation loss")
    plt.axvline(best_epoch - 1, linestyle="--", label=f"Selected epoch ({best_epoch})")
    plt.xlabel("Epoch")
    plt.ylabel("Log-loss")
    plt.title("Learning Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "learning_curves.png", dpi=220, bbox_inches="tight")
    plt.close()

    save_architecture_figure(hidden_layers)

    X_development = pd.concat([X_train, X_val])
    y_development = pd.concat([y_train, y_val])
    final_preprocessor = clone(preprocessor)
    X_development_p = final_preprocessor.fit_transform(X_development)
    X_test_final = final_preprocessor.transform(X_test)

    baseline = LogisticRegression(max_iter=2000, random_state=SEED)
    baseline.fit(X_development_p, y_development)
    baseline_metrics = evaluate(baseline, X_test_final, y_test)

    final_model = train_for_epochs(
        X_development_p, y_development, hidden_layers, best_epoch
    )

    test_pred = final_model.predict(X_test_final)
    test_prob = final_model.predict_proba(X_test_final)[:, 1]
    test_metrics = evaluate(final_model, X_test_final, y_test)
    matrix = confusion_matrix(y_test, test_pred)

    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(matrix, interpolation="nearest")
    plt.xticks([0, 1], ["0", "1"])
    plt.yticks([0, 1], ["0", "1"])
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Confusion Matrix")
    threshold = matrix.max() / 2.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, test_prob)
    plt.figure(figsize=(5.2, 4.2))
    plt.plot(fpr, tpr, label=f"ANN (AUC = {test_metrics['auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=220, bbox_inches="tight")
    plt.close()

    outputs = {
        "dataset_shape": list(data.shape),
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "architecture_selection": selection,
        "selected_architecture": list(hidden_layers),
        "selected_epochs": best_epoch,
        "baseline_test_metrics": baseline_metrics,
        "test_metrics": test_metrics,
        "confusion_matrix": matrix.tolist(),
    }

    with open(ROOT / "outputs.json", "w", encoding="utf-8") as file:
        json.dump(outputs, file, indent=2)

    print("Dataset:", data.shape)
    print("Train/validation/test:", len(X_train), len(X_val), len(X_test))
    print("\nArchitecture selection:")
    print(selection_df.to_string(index=False))
    print("\nSelected architecture:", hidden_layers)
    print("Selected epochs:", best_epoch)
    print("\nBaseline test metrics:", baseline_metrics)
    print("\nANN test metrics:", test_metrics)
    print("\nConfusion matrix:\n", matrix)
    print("\nClassification report:\n", classification_report(y_test, test_pred, digits=4))
    print("\nFigures written to:", FIGURE_DIR)


if __name__ == "__main__":
    main()
