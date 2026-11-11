
import time
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import f1_score

from src.models.nas_cnn import NASCNN
from src.data.loader import create_dataloaders


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 3
LEARNING_RATE = 0.001

# Load datasets only once
_loaders = None


def get_loaders():

    global _loaders

    if _loaders is None:

        print("Loading HAM10000 dataloaders...")

        _loaders = create_dataloaders(
            train_csv="data/splits/train.csv",
            val_csv="data/splits/val.csv",
            test_csv="data/splits/test.csv",
            image_dir="data/raw/ham10000/images",
            batch_size=32,
            num_workers=0
        )

        print("Dataloaders ready.")

    return _loaders


def evaluate_fitness(architecture):

    print("\nEvaluating architecture")

    train_loader, val_loader, _ = get_loaders()

    model = NASCNN(architecture).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    # Mixed precision
    scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)

    for epoch in range(EPOCHS):

        epoch_start = time.time()

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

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

        avg_loss = running_loss / len(train_loader)

        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {avg_loss:.4f} "
            f"| Time: {epoch_time:.1f}s"
        )

    # Validation
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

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

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print(
        f"Validation Macro F1: {macro_f1:.4f}"
    )

    del model, optimizer, scaler

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return macro_f1
