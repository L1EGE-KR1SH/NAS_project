
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import HAM10000Dataset, CLASS_MAPPING
from src.data.preprocessing import get_train_transforms


metadata_path = (
    PROJECT_ROOT / "data/splits/train.csv"
)

image_dir = (
    PROJECT_ROOT / "data/raw/ham10000/images"
)

dataset = HAM10000Dataset(
    metadata_file=metadata_path,
    image_dir=image_dir,
    transform=get_train_transforms()
)

print("Dataset length:", len(dataset))
print("Class mapping:", CLASS_MAPPING)

# Retrieve one sample
image, label = dataset[0]

print("\nSample information:")
print("Image shape:", image.shape)
print("Label:", label)
print("Label name:", list(CLASS_MAPPING.keys())[label])

# Test multiple samples
for i in range(5):
    image, label = dataset[i]

    assert image.shape == (3, 224, 224)
    assert 0 <= label < 7

print("\nSUCCESS: Dataset is working correctly.")
