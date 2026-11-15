import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import torch

from src.data.preprocessing import (
    get_train_transforms,
    get_val_transforms,
    get_test_transforms
)

image_path = (
    "C:/Users/kyunm/Desktop/minor_project/data/raw/ham10000/images/ISIC_0024306.jpg"
)

image = Image.open(image_path).convert("RGB")

train_transform = get_train_transforms()
val_transform = get_val_transforms()
test_transform = get_test_transforms()

train_image = train_transform(image)
val_image = val_transform(image)
test_image = test_transform(image)

print("Original image:", image.size)

print("\nTraining tensor:")
print("Shape:", train_image.shape)
print("Data type:", train_image.dtype)

print("\nValidation tensor:")
print("Shape:", val_image.shape)

print("\nTesting tensor:")
print("Shape:", test_image.shape)

assert train_image.shape == (3, 224, 224)
assert val_image.shape == (3, 224, 224)
assert test_image.shape == (3, 224, 224)

assert torch.isfinite(train_image).all()
assert torch.isfinite(val_image).all()
assert torch.isfinite(test_image).all()

print("\nSUCCESS: All transformations working.")
