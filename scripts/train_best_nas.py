
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from sklearn.metrics import f1_score

from src.models.nas_cnn import NASCNN
from src.data.loader import create_dataloaders
from src.training.loss import get_loss_function

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 15
LEARNING_RATE = 0.001

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BEST_ARCH_FILE = PROJECT_ROOT / "outputs/nas/best_architecture.json"

CHECKPOINT_DIR = PROJECT_ROOT / "outputs/checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = CHECKPOINT_DIR / "best_nas_model.pth"

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("Device:", DEVICE)

with open(BEST_ARCH_FILE, "r") as file:
    saved_data = json.load(file)

architecture = saved_data["architecture"]

print("\nSelected NAS architecture:")
print(json.dumps(architecture, indent=4))


train_loader, val_loader, _ = create_dataloaders(
    train_csv="data/splits/train.csv",
    val_csv="data/splits/val.csv",
    test_csv="data/splits/test.csv",
    image_dir="data/raw/ham10000/images",
    batch_size=32,
    num_workers=0
)

model = NASCNN(architecture).to(DEVICE)

print(
    "\nTrainable parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad)
)

criterion, class_weights = get_loss_function(
    metadata_path="data/splits/train.csv",
    device=DEVICE
)

print("Class weights:", class_weights)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)

best_f1 = -1.0
history = []

for epoch in range(EPOCHS):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    scheduler.step(val_f1)

    epoch_time = time.time() - epoch_start

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
        f" | Train Loss: {train_loss:.4f}"
        f" | Val Macro F1: {val_f1:.4f}"
        f" | Time: {epoch_time:.1f}s"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_macro_f1": val_f1
    })

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_f1,
                "architecture": architecture
            },
            CHECKPOINT_FILE
        )

        print("Best NAS checkpoint saved!")

import pandas as pd

history_path = PROJECT_ROOT / "outputs/nas/best_nas_training_history.csv"

pd.DataFrame(history).to_csv(
    history_path,
    index=False
)

print("\n" + "=" * 50)
print("NAS MODEL TRAINING COMPLETED")
print("=" * 50)

print(f"Best validation Macro F1: {best_f1:.4f}")
print("Checkpoint:", CHECKPOINT_FILE)
print("Training history:", history_path)
