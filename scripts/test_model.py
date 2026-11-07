
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.cnn import BaselineCNN


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = BaselineCNN(num_classes=7).to(device)

    # Generate a dummy batch
    dummy_input = torch.randn(
        32, 3, 224, 224
    ).to(device)

    # Forward pass
    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    # Count parameters
    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)

    print("Input shape:", dummy_input.shape)

    print("Output shape:", output.shape)

    print("Total parameters:", total_parameters)

    print("Output sample:", output[0])

    assert output.shape == (32, 7)

    assert torch.isfinite(output).all()

    print("\nSUCCESS: Baseline CNN is working.")


if __name__ == "__main__":
    main()
