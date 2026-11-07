
from torchvision import transforms


# Image configuration
IMAGE_SIZE = 224

# Initial normalization values.
# We will revisit these after dataset-level analysis.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def get_train_transforms():
    """
    Transformations applied to training images.
    Includes random augmentation.
    """

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),

        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1,
            saturation=0.1,
            hue=0.02
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])


def get_val_transforms():
    """
    Transformations applied to validation images.
    No random augmentation.
    """

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])


def get_test_transforms():
    """
    Transformations applied to testing images.
    No random augmentation.
    """

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])
