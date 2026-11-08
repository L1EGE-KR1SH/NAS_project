
import torch


def get_optimizer(
    model,
    learning_rate=0.001,
    weight_decay=0.0001
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    return optimizer
