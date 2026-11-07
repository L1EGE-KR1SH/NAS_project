
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.data.loader import create_dataloaders


DATA_DIR = PROJECT_ROOT / "data"

train_csv = DATA_DIR / "splits/train.csv"
val_csv = DATA_DIR / "splits/val.csv"
test_csv = DATA_DIR / "splits/test.csv"

image_dir = DATA_DIR / "raw/ham10000/images"


def main():

    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        image_dir=image_dir,
        batch_size=32,
        num_workers=0
    )

    print("Dataset sizes:")
    print("Training:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Testing:", len(test_loader.dataset))

    print("\nNumber of batches:")
    print("Training:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Testing:", len(test_loader))

    # Retrieve one training batch
    images, labels = next(iter(train_loader))

    print("\nTraining batch:")
    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("\nGPU available:", torch.cuda.is_available())

    # Verify batch
    assert images.shape == (32, 3, 224, 224)
    assert labels.shape == (32,)
    assert labels.min() >= 0
    assert labels.max() < 7

    print("\nSUCCESS: DataLoader is working correctly.")


if __name__ == "__main__":
    main()
