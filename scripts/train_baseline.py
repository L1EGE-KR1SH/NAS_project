
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd

from src.data.loader import create_dataloaders
from src.models.cnn import BaselineCNN
from src.training.loss import get_loss_function
from src.training.optimizer import get_optimizer
from src.training.trainer import train_one_epoch, evaluate


def main():

    # Configuration
    EPOCHS = 15
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_WORKERS = 0
    PATIENCE = 5

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training on:", device)

    # Paths
    data_dir = PROJECT_ROOT / "data"
    image_dir = data_dir / "raw/ham10000/images"

    train_csv = data_dir / "splits/train.csv"
    val_csv = data_dir / "splits/val.csv"
    test_csv = data_dir / "splits/test.csv"

    checkpoint_dir = PROJECT_ROOT / "outputs/checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv,
        val_csv,
        test_csv,
        image_dir,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    # Model
    model = BaselineCNN(num_classes=7).to(device)

    # Loss and optimizer
    criterion, class_weights = get_loss_function(
        train_csv,
        device
    )

    optimizer = get_optimizer(
        model,
        learning_rate=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    use_amp = device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    # Training loop
    for epoch in range(EPOCHS):

        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 50}")

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_metrics["macro_f1"])

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nTraining loss: {train_metrics['loss']:.4f}")
        print(f"Training macro F1: {train_metrics['macro_f1']:.4f}")

        print(f"Validation loss: {val_metrics['loss']:.4f}")
        print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Validation balanced accuracy: {val_metrics['balanced_accuracy']:.4f}")
        print(f"Learning rate: {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "learning_rate": current_lr
        })

        # Save best model using validation macro F1
        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_f1,
                "class_mapping": {
                    "akiec": 0,
                    "bcc": 1,
                    "bkl": 2,
                    "df": 3,
                    "mel": 4,
                    "nv": 5,
                    "vasc": 6
                }
            }, checkpoint_dir / "baseline_best.pth")

            print("\nBest model checkpoint saved!")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # Save training history
    history_path = PROJECT_ROOT / "outputs/baseline_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(history_path, index=False)

    print("\nTraining completed.")
    print("Best validation macro F1:", best_f1)
    print("Checkpoint:", checkpoint_dir / "baseline_best.pth")
    print("History:", history_path)

    # Test set is deliberately not evaluated here.
    # We will evaluate it only after finalizing the model.


if __name__ == "__main__":
    main()
