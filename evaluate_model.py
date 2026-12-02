import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

import config


def evaluate() -> dict:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Run python train_model.py before evaluation.")

    _, (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32")[..., None] / 255.0
    model = keras.models.load_model(config.MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    report = classification_report(y_test, predictions, digits=4, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.CLASSIFICATION_REPORT_PATH.write_text(report, encoding="utf-8")

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Purples", cbar=False,
        xticklabels=range(10), yticklabels=range(10), ax=ax,
    )
    ax.set_title("MNIST Confusion Matrix", fontsize=15, weight="bold")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("Actual Digit")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(fig)

    if config.MODEL_HISTORY_PATH.exists():
        history = json.loads(config.MODEL_HISTORY_PATH.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        epochs = range(1, len(history.get("accuracy", [])) + 1)
        axes[0].plot(epochs, history.get("accuracy", []), label="Training")
        axes[0].plot(epochs, history.get("val_accuracy", []), label="Validation")
        axes[0].set_title("Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[1].plot(epochs, history.get("loss", []), label="Training")
        axes[1].plot(epochs, history.get("val_loss", []), label="Validation")
        axes[1].set_title("Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(config.TRAINING_PLOT_PATH, dpi=160)
        plt.close(fig)

    correct = np.where(predictions == y_test)[0][:8]
    incorrect = np.where(predictions != y_test)[0][:8]
    selected = list(correct) + list(incorrect)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, index in zip(axes.ravel(), selected):
        ax.imshow(x_test[index].reshape(28, 28), cmap="gray")
        ax.set_title(f"Actual {y_test[index]} | Pred {predictions[index]}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.SAMPLE_PREDICTIONS_PATH, dpi=160)
    plt.close(fig)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "test_samples": len(y_test),
    }
    config.TEST_METRICS_PATH.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
