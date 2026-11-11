
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.models.nas_cnn import NASCNN
from src.data.loader import create_dataloaders
from src.data.dataset import CLASS_MAPPING


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = PROJECT_ROOT / "outputs/checkpoints/best_nas_model.pth"

OUTPUT_DIR = PROJECT_ROOT / "outputs/evaluation/nas"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
NUM_WORKERS = 0

print("Device:", DEVICE)


# ==========================================
# LOAD TEST DATA
# ==========================================

# Reuse the existing data pipeline.
# Training and validation loaders are discarded.
_, _, test_loader = create_dataloaders(
    train_csv="data/splits/train.csv",
    val_csv="data/splits/val.csv",
    test_csv="data/splits/test.csv",
    image_dir="data/raw/ham10000/images",
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS
)

print("Test samples:", len(test_loader.dataset))


# ==========================================
# LOAD CHECKPOINT
# ==========================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

architecture = checkpoint["architecture"]

model = NASCNN(architecture).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nNAS model loaded successfully!")
print("Best validation Macro F1:",
      checkpoint["best_val_macro_f1"])

print("Architecture:", architecture)


# ==========================================
# TEST EVALUATION
# ==========================================

all_labels = []
all_predictions = []

with torch.no_grad():

    for batch_index, (images, labels) in enumerate(test_loader):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        if (batch_index + 1) % 10 == 0:
            print(
                f"Processed {batch_index + 1}/"
                f"{len(test_loader)} batches"
            )


# ==========================================
# CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

balanced_acc = balanced_accuracy_score(
    all_labels,
    all_predictions
)

macro_precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("NAS MODEL - FINAL TEST RESULTS")
print("=" * 55)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Macro Precision:   {macro_precision:.4f}")
print(f"Macro Recall:      {macro_recall:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Weighted F1:       {weighted_f1:.4f}")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

class_names = [
    name for name, index in sorted(
        CLASS_MAPPING.items(),
        key=lambda item: item[1]
    )
]

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")
print(report_df.round(4))

report_df.to_csv(
    OUTPUT_DIR / "nas_classification_report.csv"
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("NAS Model - Test Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "nas_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# SAVE METRICS
# ==========================================

summary = {
    "accuracy": accuracy,
    "balanced_accuracy": balanced_acc,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "nas_test_metrics.csv",
    index=False
)


# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 55)
print("NAS MODEL EVALUATION COMPLETED")
print("=" * 55)

print("Results saved at:", OUTPUT_DIR)
