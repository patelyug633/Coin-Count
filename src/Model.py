"""Train and evaluate a pretrained ResNet-18 coin classifier.

Run from any working directory with:
    python src/Model.py

Folder names under ``dataset/Labeled`` provide labels. ``nickle`` and
``unkown`` are accepted as existing spellings for Nickel and Unknown; Dollar
is intentionally excluded.
"""

from __future__ import annotations

import copy
import json
import os
import random
from collections import Counter
from pathlib import Path

# Keep runtime caches inside the writable project workspace.
ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "dataset" / "model_training" / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


LABELED_DIR = ROOT / "dataset" / "Labeled"
OUTPUT_DIR = ROOT / "dataset" / "model_training" / "resnet18"
CLASS_NAMES = ["Penny", "Quarter", "Nickel", "Dime", "Unknown"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
FOLDER_TO_CLASS = {
    "penny": "Penny",
    "quarter": "Quarter",
    "nickel": "Nickel",
    "nickle": "Nickel",
    "dime": "Dime",
    "unknown": "Unknown",
    "unkown": "Unknown",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
PATIENCE = 4


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_images(labeled_dir: Path) -> dict[int, list[Path]]:
    """Collect labeled crops, normalizing known folder spelling variants."""
    if not labeled_dir.is_dir():
        raise FileNotFoundError(f"Labeled image directory not found: {labeled_dir}")

    samples = {index: [] for index in range(len(CLASS_NAMES))}
    ignored_folders: list[str] = []
    for folder in sorted(labeled_dir.iterdir()):
        if not folder.is_dir():
            continue
        class_name = FOLDER_TO_CLASS.get(folder.name.lower())
        if class_name is None:
            ignored_folders.append(folder.name)
            continue
        class_index = CLASS_TO_INDEX[class_name]
        samples[class_index].extend(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if ignored_folders:
        print("Ignoring folders with no configured class:", ", ".join(ignored_folders))
    return samples


def split_samples(
    samples_by_class: dict[int, list[Path]], seed: int = SEED
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Create deterministic per-class train/validation/test splits."""
    rng = random.Random(seed)
    train: list[tuple[Path, int]] = []
    validation: list[tuple[Path, int]] = []
    test: list[tuple[Path, int]] = []

    for class_index, paths in samples_by_class.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        count = len(paths)
        if count == 0:
            continue

        # Preserve at least one training example. With only two examples,
        # reserve one for train and one for test; validation is not possible.
        if count == 1:
            n_train, n_validation = 1, 0
        elif count == 2:
            n_train, n_validation = 1, 0
        else:
            n_test = max(1, round(count * 0.15))
            n_validation = max(1, round(count * 0.15))
            n_train = count - n_test - n_validation
            if n_train < 1:
                n_train, n_validation, n_test = count - 2, 1, 1

        train.extend((path, class_index) for path in paths[:n_train])
        validation.extend(
            (path, class_index)
            for path in paths[n_train:n_train + n_validation]
        )
        test.extend((path, class_index) for path in paths[n_train + n_validation:])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


class CoinImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms():
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.78, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.025),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    return train_transform, evaluation_transform


def make_loaders(train_samples, validation_samples, test_samples):
    train_transform, evaluation_transform = build_transforms()
    train_loader = DataLoader(
        CoinImageDataset(train_samples, train_transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    validation_loader = DataLoader(
        CoinImageDataset(validation_samples, evaluation_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    test_loader = DataLoader(
        CoinImageDataset(test_samples, evaluation_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    return train_loader, validation_loader, test_loader


def build_model(device: torch.device) -> nn.Module:
    """Load ImageNet-pretrained ResNet-18 and replace its classification head."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model.to(device)


def class_weight_tensor(train_samples: list[tuple[Path, int]], device: torch.device) -> torch.Tensor:
    counts = Counter(label for _, label in train_samples)
    weights = [
        (len(train_samples) / max(1, len(CLASS_NAMES) * counts.get(index, 0))) ** 0.5
        for index in range(len(CLASS_NAMES))
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    if total == 0:
        return float("nan"), float("nan")
    return total_loss / total, total_correct / total


def train_model(model, train_loader, validation_loader, train_samples, device):
    weights = class_weight_tensor(train_samples, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-4,
        weight_decay=1e-4,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    history = {"train_loss": [], "validation_loss": [], "train_accuracy": [], "validation_accuracy": []}
    best_state = copy.deepcopy(model.state_dict())
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, criterion, device
        )
        scheduler.step(validation_loss)

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"train loss={train_loss:.4f} acc={train_accuracy:.3f} "
            f"val loss={validation_loss:.4f} acc={validation_accuracy:.3f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: validation loss stopped improving.")
                break

    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_labels = []
    all_predictions = []
    all_probabilities = []
    for images, labels in loader:
        logits = model(images.to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(probabilities.argmax(axis=1).tolist())
        all_probabilities.extend(probabilities.tolist())
    return (
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
        np.asarray(all_probabilities, dtype=np.float64),
    )


def save_learning_curves(history: dict[str, list[float]], output_dir: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["validation_loss"], marker="o", label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Train")
    axes[1].plot(epochs, history["validation_accuracy"], marker="o", label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(figure)


def evaluate_and_save(model, loader, device, output_dir: Path) -> dict:
    labels, predictions, probabilities = predict(model, loader, device)
    label_ids = list(range(len(CLASS_NAMES)))
    matrix = confusion_matrix(labels, predictions, labels=label_ids)

    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axis, cmap="Blues", values_format="d", colorbar=False
    )
    axis.set_title("Test confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    binary_labels = label_binarize(labels, classes=label_ids)
    auc_by_class = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        targets = binary_labels[:, class_index]
        if targets.size == 0 or len(np.unique(targets)) < 2:
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            targets, probabilities[:, class_index]
        )
        auc = roc_auc_score(targets, probabilities[:, class_index])
        auc_by_class[class_name] = float(auc)
        axis.plot(false_positive_rate, true_positive_rate,
                  label=f"{class_name} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(title="One-vs-rest ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "roc_curves.png", dpi=160)
    plt.close(figure)

    report = classification_report(
        labels,
        predictions,
        labels=label_ids,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "test_accuracy": float(accuracy_score(labels, predictions)) if labels.size else None,
        "test_macro_f1": report["macro avg"]["f1-score"],
        "test_classification_report": report,
        "test_roc_auc_by_class": auc_by_class,
        "test_sample_count": int(labels.size),
        "test_confusion_matrix": matrix.tolist(),
    }
    with (output_dir / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def main() -> None:
    seed_everything()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(OUTPUT_DIR / "torch_cache"))
    device = get_device()
    print(f"Device: {device}")
    print(f"Labeled data: {LABELED_DIR}")

    samples_by_class = collect_images(LABELED_DIR)
    for class_index, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name}: {len(samples_by_class[class_index])} labeled crops")
    print("Dollar: excluded")

    train_samples, validation_samples, test_samples = split_samples(samples_by_class)
    print(
        f"Split sizes: train={len(train_samples)}, "
        f"validation={len(validation_samples)}, test={len(test_samples)}"
    )
    if len(samples_by_class[CLASS_TO_INDEX["Unknown"]]) < 10:
        print(
            "WARNING: Unknown has fewer than 10 crops. Its test metrics are "
            "not reliable; add more independent Unknown examples."
        )
    print(
        "WARNING: crops are split individually because their source-photo IDs "
        "are not stored with the crop filenames. Similar crops from one photo "
        "may appear in more than one split."
    )

    train_loader, validation_loader, test_loader = make_loaders(
        train_samples, validation_samples, test_samples
    )
    model = build_model(device)
    model, history = train_model(
        model, train_loader, validation_loader, train_samples, device
    )
    save_learning_curves(history, OUTPUT_DIR)
    metrics = evaluate_and_save(model, test_loader, device, OUTPUT_DIR)

    checkpoint = {
        "model_name": "resnet18",
        "class_names": CLASS_NAMES,
        "class_to_index": CLASS_TO_INDEX,
        "image_size": IMAGE_SIZE,
        "model_state_dict": model.cpu().state_dict(),
    }
    torch.save(checkpoint, OUTPUT_DIR / "coin_resnet18.pth")
    with (OUTPUT_DIR / "training_history.json").open("w") as file:
        json.dump(history, file, indent=2)

    print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
    print(f"Test macro F1: {metrics['test_macro_f1']:.3f}")
    print(f"Artifacts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
