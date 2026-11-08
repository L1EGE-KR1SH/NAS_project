
import pandas as pd
import torch
import torch.nn as nn

from src.data.dataset import CLASS_MAPPING


def calculate_class_weights(metadata_path, device):

    metadata = pd.read_csv(metadata_path)

    # Count samples in the fixed class order
    class_counts = (
        metadata["dx"]
        .value_counts()
        .reindex(list(CLASS_MAPPING.keys()), fill_value=0)
    )

    if (class_counts == 0).any():
        raise ValueError("One or more classes have no training samples.")

    total_samples = class_counts.sum()
    num_classes = len(CLASS_MAPPING)

    weights = total_samples / (num_classes * class_counts)

    return torch.tensor(
        weights.values,
        dtype=torch.float32,
        device=device
    )


def get_loss_function(metadata_path, device):

    class_weights = calculate_class_weights(
        metadata_path,
        device
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    return criterion, class_weights
