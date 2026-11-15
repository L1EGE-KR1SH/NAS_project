
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from src.models.cnn import BaselineCNN
from src.data.preprocessing import get_val_transforms
from src.data.dataset import CLASS_MAPPING


class ImagePredictor:
    def __init__(self, checkpoint_path="outputs/checkpoints/baseline_best.pth"):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        self.transform = get_val_transforms()

        self.model = BaselineCNN(num_classes=len(CLASS_MAPPING)).to(
            self.device
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.class_mapping = CLASS_MAPPING
        self.idx_to_class = {
            index: class_name
            for class_name, index in self.class_mapping.items()
        }

        print(f"Model loaded successfully on {self.device}")

    @torch.inference_mode()
    def predict(self, image_path):
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except Exception as error:
            raise ValueError(
                f"Could not open image: {error}"
            ) from error

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(image_tensor)
        probabilities = F.softmax(logits, dim=1)[0]

        predicted_index = probabilities.argmax().item()
        predicted_class = self.idx_to_class[predicted_index]

        results = {
            "predicted_class": predicted_class,
            "confidence": probabilities[predicted_index].item() * 100,
            "probabilities": {
                self.idx_to_class[i]: probabilities[i].item() * 100
                for i in range(len(self.idx_to_class))
            }
        }

        return results
