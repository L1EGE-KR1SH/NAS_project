
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.cnn import BaselineCNN
from src.training.loss import get_loss_function
from src.training.optimizer import get_optimizer


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = BaselineCNN(num_classes=7).to(device)

    metadata_path = (
        PROJECT_ROOT / "data/splits/train.csv"
    )

    # Loss function
    criterion, weights = get_loss_function(
        metadata_path,
        device
    )

    # Optimizer
    optimizer = get_optimizer(model)

    # Dummy batch
    images = torch.randn(
        8, 3, 224, 224
    ).to(device)

    labels = torch.randint(
        0, 7, (8,)
    ).to(device)

    # Forward pass
    outputs = model(images)

    # Calculate loss
    loss = criterion(outputs, labels)

    print("Device:", device)
    print("Class weights:", weights)
    print("Output shape:", outputs.shape)
    print("Loss:", loss.item())
    print("Optimizer:", type(optimizer).__name__)

    assert outputs.shape == (8, 7)
    assert torch.isfinite(loss)

    print("\nSUCCESS: Training setup is working.")


if __name__ == "__main__":
    main()
