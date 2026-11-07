
import torch
from torch.utils.data import DataLoader

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import (
    get_train_transforms,
    get_val_transforms,
    get_test_transforms
)


def create_dataloaders(
    train_csv,
    val_csv,
    test_csv,
    image_dir,
    batch_size=32,
    num_workers=0
):

    # Create datasets
    train_dataset = HAM10000Dataset(
        metadata_file=train_csv,
        image_dir=image_dir,
        transform=get_train_transforms()
    )

    val_dataset = HAM10000Dataset(
        metadata_file=val_csv,
        image_dir=image_dir,
        transform=get_val_transforms()
    )

    test_dataset = HAM10000Dataset(
        metadata_file=test_csv,
        image_dir=image_dir,
        transform=get_test_transforms()
    )

    # GPU memory optimization
    pin_memory = torch.cuda.is_available()

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0
    )

    return train_loader, val_loader, test_loader
