
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


CLASS_MAPPING = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6
}


class HAM10000Dataset(Dataset):

    def __init__(self, metadata_file, image_dir, transform=None):

        self.metadata = pd.read_csv(metadata_file)
        self.image_dir = Path(image_dir)
        self.transform = transform

        # Validate required columns
        required_columns = {"image_id", "dx"}

        if not required_columns.issubset(self.metadata.columns):
            raise ValueError(
                f"Metadata must contain {required_columns}"
            )

        # Validate diagnostic labels
        unknown_labels = (
            set(self.metadata["dx"].dropna().unique())
            - set(CLASS_MAPPING.keys())
        )

        if unknown_labels:
            raise ValueError(
                f"Unknown diagnostic labels: {unknown_labels}"
            )

        if self.metadata["dx"].isna().any():
            raise ValueError("Missing diagnostic labels found.")

        if self.metadata["image_id"].isna().any():
            raise ValueError("Missing image IDs found.")

        # Convert diagnostic labels into integers
        self.metadata["label"] = (
            self.metadata["dx"].map(CLASS_MAPPING)
        )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        image_id = row["image_id"]
        label = int(row["label"])

        image_path = self.image_dir / f"{image_id}.jpg"

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Apply transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, label
