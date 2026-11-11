import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import torch
import matplotlib.pyplot as plt

from src.models.cnn import BaselineCNN
from src.data.loader import create_dataloaders
from src.evaluation.metrics import calculate_metrics

# -----------------------------
# CONFIGURATION
# -----------------------------

TRAIN_CSV = "data/splits/train.csv"
VAL_CSV = "data/splits/val.csv"
TEST_CSV = "data/splits/test.csv"

IMAGE_DIR = "data/raw/ham10000/images"

CHECKPOINT_PATH = "outputs/checkpoints/baseline_best.pth"
OUTPUT_DIR = "outputs/evaluation"

BATCH_SIZE = 32

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------
# DEVICE
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# -----------------------------
# LOAD DATA
# -----------------------------

_, _, test_loader = create_dataloaders(
    train_csv=TRAIN_CSV,
    val_csv=VAL_CSV,
    test_csv=TEST_CSV,
    image_dir=IMAGE_DIR,
    batch_size=BATCH_SIZE,
    num_workers=0
)

print("Test samples:", len(test_loader.dataset))


# -----------------------------
# LOAD MODEL
# -----------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

model = BaselineCNN(num_classes=7).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation F1:", checkpoint["best_val_macro_f1"])


# -----------------------------
# TEST EVALUATION
# -----------------------------

all_predictions = []
all_labels = []

with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())


# -----------------------------
# CALCULATE METRICS
# -----------------------------

results = calculate_metrics(
    y_true=all_labels,
    y_pred=all_predictions,
    class_names=CLASS_NAMES
)

print("\n========== TEST RESULTS ==========")

for key in [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
]:
    print(f"{key}: {results[key]:.4f}")


print("\n========== CLASSIFICATION REPORT ==========")
print(results["classification_report"])


# -----------------------------
# SAVE RESULTS
# -----------------------------

report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")

with open(report_path, "w") as f:
    f.write(results["classification_report"])

metrics_to_save = {
    key: float(results[key])
    for key in [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]
}

with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
    json.dump(metrics_to_save, f, indent=4)


# -----------------------------
# CONFUSION MATRIX
# -----------------------------

matrix = results["confusion_matrix"]

plt.figure(figsize=(9, 7))

plt.imshow(matrix, interpolation="nearest")
plt.title("Baseline CNN - Test Confusion Matrix")
plt.colorbar()

plt.xticks(range(7), CLASS_NAMES, rotation=45)
plt.yticks(range(7), CLASS_NAMES)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(7):
    for j in range(7):
        plt.text(j, i, str(matrix[i, j]), ha="center", va="center")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully!")
print("Results saved in:", OUTPUT_DIR)
