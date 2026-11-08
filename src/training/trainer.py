
import torch
from sklearn.metrics import f1_score, balanced_accuracy_score
from tqdm import tqdm


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler
):
    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    use_amp = device.type == "cuda"

    progress = tqdm(loader, desc="Training")

    for images, labels in progress:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        progress.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader.dataset)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "loss": avg_loss,
        "macro_f1": macro_f1
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    use_amp = device.type == "cuda"

    for images, labels in tqdm(loader, desc="Validation"):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)

    accuracy = sum(
        p == y for p, y in zip(all_predictions, all_labels)
    ) / len(all_labels)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        all_labels,
        all_predictions
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc
    }
