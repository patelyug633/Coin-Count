"""Train and evaluate a pretrained ResNet-18 coin classifier.

Run from any working directory with:
    python src/Model.py

Folder names under ``dataset/unprocessed`` provide labels. The detector makes
in-memory crops, and splits are grouped by source photograph to reduce leakage.
``nickle`` and ``unkown`` are accepted as existing spelling variants; Dollar
is intentionally excluded.
"""

from __future__ import annotations

import copy
import json
import os
import random
from collections import Counter, OrderedDict
from pathlib import Path

# Keep runtime caches inside the writable project workspace.
ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "dataset" / "model_training" / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    from src.Segmentation_up_v1 import CoinDetector
except ImportError:
    from Segmentation_up_v1 import CoinDetector


SOURCE_DIR = ROOT / "dataset" / "unprocessed"
OUTPUT_DIR = ROOT / "model" / "model_training" / "resnet18"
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
EPOCHS = 20
PATIENCE = 4
LEARNING_RATE = 1e-3
BACKBONE_LEARNING_RATE = 1e-5
FINE_TUNE_HEAD_LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.08

TrainingSample = tuple[Path, tuple[int, int, int, int], int]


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


def collect_source_crops(source_dir: Path) -> dict[int, list[TrainingSample]]:
    """Detect coin crops in labeled source photos without writing crop files."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Labeled source directory not found: {source_dir}")

    samples: dict[int, list[TrainingSample]] = {
        index: [] for index in range(len(CLASS_NAMES))
    }
    ignored_folders: list[str] = []
    detector = CoinDetector(dataset_dir=ROOT / "dataset")
    for folder in sorted(source_dir.iterdir()):
        if not folder.is_dir():
            continue
        class_name = FOLDER_TO_CLASS.get(folder.name.lower())
        if class_name is None:
            ignored_folders.append(folder.name)
            continue
        class_index = CLASS_TO_INDEX[class_name]
        for image_path in sorted(folder.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Could not load source image: {image_path}")
                continue
            detections = detector.apply_filters(detector.detect(image))
            samples[class_index].extend(
                (image_path, detection.box, class_index)
                for detection in detections
            )
            print(f"{image_path.name}: {len(detections)} detected coin crops")

    if ignored_folders:
        print("Ignoring folders with no configured class:", ", ".join(ignored_folders))
    return samples


def split_samples(
    samples_by_class: dict[int, list[TrainingSample]], seed: int = SEED
) -> tuple[list[TrainingSample], list[TrainingSample], list[TrainingSample]]:
    """Split by source photograph so its crops never cross split boundaries."""
    rng = random.Random(seed)
    train: list[TrainingSample] = []
    validation: list[TrainingSample] = []
    test: list[TrainingSample] = []

    for class_index, records in samples_by_class.items():
        source_groups: dict[Path, list[TrainingSample]] = {}
        for record in records:
            source_groups.setdefault(record[0], []).append(record)
        source_paths = sorted(source_groups)
        rng.shuffle(source_paths)
        count = len(source_paths)
        if count == 0:
            continue

        # A single-photo class can train, but cannot provide an independent
        # validation/test example. With two photos, reserve one for test.
        if count == 1:
            n_train, n_validation, n_test = 1, 0, 0
        elif count == 2:
            n_train, n_validation, n_test = 1, 0, 1
        else:
            n_test = max(1, round(count * 0.2))
            n_validation = max(1, round(count * 0.2))
            n_train = count - n_test - n_validation
            if n_train < 1:
                n_train, n_validation, n_test = count - 2, 1, 1

        train_paths = source_paths[:n_train]
        validation_paths = source_paths[n_train:n_train + n_validation]
        test_paths = source_paths[n_train + n_validation:n_train + n_validation + n_test]
        for path in train_paths:
            train.extend(source_groups[path])
        for path in validation_paths:
            validation.extend(source_groups[path])
        for path in test_paths:
            test.extend(source_groups[path])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


class CoinImageDataset(Dataset):
    def __init__(self, samples: list[TrainingSample], transform=None) -> None:
        self.samples = samples
        self.transform = transform
        self._image_cache: OrderedDict[Path, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, box, label = self.samples[index]
        if path not in self._image_cache:
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(f"Could not load training image: {path}")
            self._image_cache[path] = image
            if len(self._image_cache) > 2:
                self._image_cache.popitem(last=False)
        else:
            self._image_cache.move_to_end(path)
        x1, y1, x2, y2 = box
        crop = self._image_cache[path][y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError(f"Invalid crop {box} in {path}")
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms():
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.65, 1.0), ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.18, hue=0.035),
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


def build_model(
    device: torch.device,
    checkpoint_path: Path | None = None,
    unfreeze_layer4: bool = False,
) -> nn.Module:
    """Load saved/ImageNet weights and choose the trainable ResNet stages."""
    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"Continuing training from coin checkpoint: {checkpoint_path}")
    else:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        print("No coin checkpoint found; initializing from ImageNet weights.")

    for parameter in model.parameters():
        parameter.requires_grad = False
    if unfreeze_layer4:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    return model.to(device)


def class_weight_tensor(train_samples: list[TrainingSample], device: torch.device) -> torch.Tensor:
    counts = Counter(sample[2] for sample in train_samples)
    weights = [
        (len(train_samples) / max(1, len(CLASS_NAMES) * counts.get(index, 0))) ** 0.5
        for index in range(len(CLASS_NAMES))
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        # The convolutional backbone is frozen, so keep its BatchNorm running
        # statistics fixed as well. Updating them on this small dataset can
        # shift pretrained features and hurt performance on new photos.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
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
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)
    parameter_groups = []
    if any(parameter.requires_grad for parameter in model.layer4.parameters()):
        parameter_groups.append({
            "params": [p for p in model.layer4.parameters() if p.requires_grad],
            "lr": BACKBONE_LEARNING_RATE,
        })
    parameter_groups.append({
        "params": [p for p in model.fc.parameters() if p.requires_grad],
        "lr": FINE_TUNE_HEAD_LEARNING_RATE,
    })
    optimizer = AdamW(parameter_groups, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    history = {"train_loss": [], "validation_loss": [], "train_accuracy": [], "validation_accuracy": []}
    best_state = copy.deepcopy(model.state_dict())
    # Preserve the starting model unless fine-tuning improves validation accuracy.
    best_validation_loss, best_validation_accuracy = run_epoch(
        model, validation_loader, criterion, device
    )
    print(
        f"Starting validation loss: {best_validation_loss:.4f}; "
        f"accuracy: {best_validation_accuracy:.3f}"
    )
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

        # Select by actual classification accuracy to avoid continuing to
        # train merely to make already-correct predictions more confident.
        if validation_accuracy > best_validation_accuracy:
            best_validation_loss = validation_loss
            best_validation_accuracy = validation_accuracy
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: validation accuracy stopped improving.")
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
    present_labels = sorted(set(labels.tolist()))
    present_macro_f1 = (
        float(f1_score(labels, predictions, labels=present_labels, average="macro", zero_division=0))
        if labels.size else None
    )
    metrics = {
        "test_accuracy": float(accuracy_score(labels, predictions)) if labels.size else None,
        "test_macro_f1_present_classes": present_macro_f1,
        "test_classes_present": [CLASS_NAMES[index] for index in present_labels],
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
    print(f"Labeled source photos: {SOURCE_DIR}")

    samples_by_class = collect_source_crops(SOURCE_DIR)
    for class_index, class_name in enumerate(CLASS_NAMES):
        source_count = len({sample[0] for sample in samples_by_class[class_index]})
        print(
            f"{class_name}: {len(samples_by_class[class_index])} detected crops "
            f"from {source_count} source photos"
        )
    print("Dollar: excluded")

    train_samples, validation_samples, test_samples = split_samples(samples_by_class)
    print(
        f"Split sizes: train={len(train_samples)}, "
        f"validation={len(validation_samples)}, test={len(test_samples)}"
    )
    unknown_source_count = len({
        sample[0] for sample in samples_by_class[CLASS_TO_INDEX["Unknown"]]
    })
    if unknown_source_count <= 1:
        print(
            "WARNING: Unknown has only one source photo. It is kept in the "
            "training split and has no independent validation/test examples."
        )
    print("Splits are grouped by source photo to prevent photo-level leakage.")

    train_loader, validation_loader, test_loader = make_loaders(
        train_samples, validation_samples, test_samples
    )
    checkpoint_path = OUTPUT_DIR / "coin_resnet18.pth"
    class_weights = class_weight_tensor(train_samples, device)
    selection_loss = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=LABEL_SMOOTHING
    )

    # Compare against the classifier trained on the clean dataset, using only
    # validation photos for model selection.
    existing_model = build_model(device, checkpoint_path=checkpoint_path)
    existing_val_loss, existing_val_accuracy = run_epoch(
        existing_model, validation_loader, selection_loss, device
    )
    print(
        f"Current clean-data checkpoint: validation loss={existing_val_loss:.4f}, "
        f"accuracy={existing_val_accuracy:.3f}"
    )

    candidate_model = build_model(
        device, checkpoint_path=None, unfreeze_layer4=True
    )
    candidate_model, history = train_model(
        candidate_model, train_loader, validation_loader, train_samples, device
    )
    candidate_val_loss, candidate_val_accuracy = run_epoch(
        candidate_model, validation_loader, selection_loss, device
    )
    print(
        f"Fine-tuned candidate: validation loss={candidate_val_loss:.4f}, "
        f"accuracy={candidate_val_accuracy:.3f}"
    )

    candidate_is_better = (
        candidate_val_accuracy > existing_val_accuracy
        or (
            candidate_val_accuracy == existing_val_accuracy
            and candidate_val_loss < existing_val_loss
        )
    )
    if candidate_is_better:
        print("Validation improved; using the fine-tuned candidate.")
        model = candidate_model
        checkpoint = {
            "model_name": "resnet18",
            "class_names": CLASS_NAMES,
            "class_to_index": CLASS_TO_INDEX,
            "image_size": IMAGE_SIZE,
            "model_state_dict": model.cpu().state_dict(),
        }
        torch.save(checkpoint, checkpoint_path)
        save_learning_curves(history, OUTPUT_DIR)
        with (OUTPUT_DIR / "training_history.json").open("w") as file:
            json.dump(history, file, indent=2)
        selected_validation_accuracy = candidate_val_accuracy
    else:
        print("The clean-data checkpoint validated better; retaining it.")
        model = existing_model
        candidate_dir = OUTPUT_DIR / "layer4_candidate"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        save_learning_curves(history, candidate_dir)
        with (candidate_dir / "training_history.json").open("w") as file:
            json.dump(history, file, indent=2)
        selected_validation_accuracy = existing_val_accuracy

    metrics = evaluate_and_save(model, test_loader, device, OUTPUT_DIR)
    metrics["photo_held_out_validation_accuracy"] = selected_validation_accuracy
    metrics["selected_model"] = (
        "layer4_fine_tuned" if candidate_is_better else "clean_data_linear_probe"
    )
    with (OUTPUT_DIR / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)

    print(f"Test accuracy: {metrics['test_accuracy']:.3f}")
    if metrics["test_macro_f1_present_classes"] is not None:
        print(f"Test macro F1 (classes present): {metrics['test_macro_f1_present_classes']:.3f}")
    print(f"Artifacts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
