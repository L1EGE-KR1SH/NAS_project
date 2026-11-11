
import random
import torch
import torch.nn as nn


# ==========================================
# 1. NAS SEARCH SPACE
# ==========================================

SEARCH_SPACE = {
    "num_blocks": [2, 3, 4, 5],
    "filters": [32, 64, 128, 256],
    "kernel_sizes": [3, 5],
    "activations": ["relu", "leaky_relu"],
    "pooling": ["max", "avg"],
    "dropout": [0.2, 0.3, 0.4, 0.5],
    "fc_units": [64, 128, 256]
}


# ==========================================
# 2. ARCHITECTURE GENERATOR
# ==========================================

def sample_architecture():

    num_blocks = random.choice(SEARCH_SPACE["num_blocks"])

    architecture = {
        "num_blocks": num_blocks,
        "filters": [
            random.choice(SEARCH_SPACE["filters"])
            for _ in range(num_blocks)
        ],
        "kernel_sizes": [
            random.choice(SEARCH_SPACE["kernel_sizes"])
            for _ in range(num_blocks)
        ],
        "activations": [
            random.choice(SEARCH_SPACE["activations"])
            for _ in range(num_blocks)
        ],
        "pooling": [
            random.choice(SEARCH_SPACE["pooling"])
            for _ in range(num_blocks)
        ],
        "dropout": random.choice(SEARCH_SPACE["dropout"]),
        "fc_units": random.choice(SEARCH_SPACE["fc_units"])
    }

    return architecture


# ==========================================
# 3. ARCHITECTURE VALIDATION
# ==========================================

def validate_architecture(config):

    n = config["num_blocks"]

    if n not in SEARCH_SPACE["num_blocks"]:
        raise ValueError("Invalid number of blocks")

    for key in ["filters", "kernel_sizes", "activations", "pooling"]:
        if len(config[key]) != n:
            raise ValueError(f"{key} must contain {n} values")

    for value in config["filters"]:
        if value not in SEARCH_SPACE["filters"]:
            raise ValueError("Invalid filter count")

    for value in config["kernel_sizes"]:
        if value not in SEARCH_SPACE["kernel_sizes"]:
            raise ValueError("Invalid kernel size")

    for value in config["activations"]:
        if value not in SEARCH_SPACE["activations"]:
            raise ValueError("Invalid activation")

    for value in config["pooling"]:
        if value not in SEARCH_SPACE["pooling"]:
            raise ValueError("Invalid pooling type")

    if config["dropout"] not in SEARCH_SPACE["dropout"]:
        raise ValueError("Invalid dropout")

    if config["fc_units"] not in SEARCH_SPACE["fc_units"]:
        raise ValueError("Invalid FC units")

    return True


# ==========================================
# 4. DYNAMIC CNN MODEL
# ==========================================

class NASCNN(nn.Module):

    def __init__(self, config, num_classes=7):

        super().__init__()

        validate_architecture(config)

        self.config = config

        layers = []
        in_channels = 3

        for i in range(config["num_blocks"]):

            out_channels = config["filters"][i]
            kernel_size = config["kernel_sizes"][i]

            # Convolution
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False
                )
            )

            layers.append(nn.BatchNorm2d(out_channels))

            # Activation
            if config["activations"][i] == "relu":
                layers.append(nn.ReLU(inplace=True))
            else:
                layers.append(nn.LeakyReLU(0.1, inplace=True))

            # Pooling
            if config["pooling"][i] == "max":
                layers.append(nn.MaxPool2d(kernel_size=2))
            else:
                layers.append(nn.AvgPool2d(kernel_size=2))

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Adaptive pooling supports different image dimensions
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, config["fc_units"]),
            nn.ReLU(inplace=True),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["fc_units"], num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)

        return x
