"""Coin segmentation, denomination inference, and US value aggregation.

The Streamlit app can pass uploaded image bytes to ``CoinCountingPipeline``.
Crops exist only in memory; this module never writes coin crops or modifies
the model checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

try:
    from src.Segmentation_up_v1 import CoinDetector, Detection
except ImportError:  # Supports running with src/ as the working directory.
    from Segmentation_up_v1 import CoinDetector, Detection


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COIN_CHECKPOINT = (
    PROJECT_ROOT / "model" / "model_training" / "resnet18" / "coin_resnet18.pth"
)
CLASS_VALUES_CENTS = {
    "Penny": 1,
    "Nickel": 5,
    "Dime": 10,
    "Quarter": 25,
}
MAX_DETECTION_SIDE = 2048


@dataclass
class CoinResult:
    denomination: str
    confidence: float
    box: tuple[int, int, int, int]
    value_cents: int | None


@dataclass
class CoinCountResult:
    total_cents: int
    coins: list[CoinResult]
    annotated_image: np.ndarray
    denomination_counts: dict[str, int]

    @property
    def total_usd(self) -> float:
        return self.total_cents / 100

    @property
    def unknown_count(self) -> int:
        return sum(coin.denomination == "Unknown" for coin in self.coins)


class CoinCountingPipeline:
    """Reusable backend for a Streamlit coin-counting interface."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_COIN_CHECKPOINT,
        device: str | torch.device | None = None,
        detector: CoinDetector | None = None,
        batch_size: int = 8,
        max_detection_side: int = MAX_DETECTION_SIDE,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Coin classifier checkpoint not found: {self.checkpoint_path}"
            )

        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.detector = detector or CoinDetector(dataset_dir=PROJECT_ROOT / "dataset")
        self.batch_size = max(1, int(batch_size))
        self.max_detection_side = max(512, int(max_detection_side))

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if "model_state_dict" not in checkpoint or "class_names" not in checkpoint:
            raise ValueError(
                "Expected the trained coin checkpoint with model_state_dict and class_names."
            )

        self.class_names = list(checkpoint["class_names"])
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(self.class_names))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model = model.to(self.device).eval()

        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    @staticmethod
    def _to_rgb_array(image: Any) -> np.ndarray:
        """Convert Streamlit upload bytes/PIL/NumPy RGB input to RGB pixels."""
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] not in (3, 4):
                raise ValueError("Image array must have 3 (RGB) or 4 (RGBA) channels.")
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return np.ascontiguousarray(image.astype(np.uint8))

        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB"))

        if hasattr(image, "getvalue"):
            image = image.getvalue()
        elif hasattr(image, "read"):
            image = image.read()

        if isinstance(image, (bytes, bytearray, memoryview)):
            with Image.open(BytesIO(bytes(image))) as decoded:
                return np.asarray(decoded.convert("RGB"))

        raise TypeError("Pass an uploaded image, image bytes, PIL image, or RGB NumPy array.")

    def _classify_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []

        tensors = []
        for crop_bgr in crops:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            tensors.append(self.preprocess(Image.fromarray(crop_rgb)))

        predictions: list[tuple[str, float]] = []
        with torch.inference_mode():
            for start in range(0, len(tensors), self.batch_size):
                batch = torch.stack(tensors[start:start + self.batch_size]).to(self.device)
                probabilities = torch.softmax(self.model(batch), dim=1)
                scores, class_ids = probabilities.max(dim=1)
                predictions.extend(
                    (self.class_names[class_id], float(score))
                    for class_id, score in zip(class_ids.cpu().tolist(), scores.cpu().tolist())
                )
        return predictions

    def predict(self, image: Any) -> CoinCountResult:
        """Detect coins in an image, classify each in memory, and sum known values."""
        rgb_image = self._to_rgb_array(image)
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        original_height, original_width = bgr_image.shape[:2]
        longest_side = max(original_height, original_width)
        detection_scale = min(1.0, self.max_detection_side / longest_side)
        if detection_scale < 1.0:
            detection_image = cv2.resize(
                bgr_image,
                None,
                fx=detection_scale,
                fy=detection_scale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            detection_image = bgr_image

        detections = self.detector.detect(detection_image)
        if detection_scale < 1.0:
            scale_x = original_width / detection_image.shape[1]
            scale_y = original_height / detection_image.shape[0]
            detections = [
                Detection(
                    box=(
                        max(0, int(round(detection.box[0] * scale_x))),
                        max(0, int(round(detection.box[1] * scale_y))),
                        min(original_width, int(round(detection.box[2] * scale_x))),
                        min(original_height, int(round(detection.box[3] * scale_y))),
                    ),
                    score=detection.score,
                    pyramid_level=detection.pyramid_level,
                )
                for detection in detections
            ]
        detections = self.detector.apply_filters(detections)
        crops = [
            bgr_image[d.box[1]:d.box[3], d.box[0]:d.box[2]]
            for d in detections
        ]
        classifications = self._classify_crops(crops)

        annotated = bgr_image.copy()
        coin_results: list[CoinResult] = []

        for detection, (denomination, confidence) in zip(detections, classifications):
            value_cents = CLASS_VALUES_CENTS.get(denomination)

            x1, y1, x2, y2 = detection.box
            # OpenCV uses BGR: red for Unknown, green for valued coins.
            color = (0, 0, 255) if denomination == "Unknown" else (0, 220, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{denomination} {confidence:.0%}"
            text_y = max(22, y1 - 8)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
            coin_results.append(
                CoinResult(denomination, confidence, detection.box, value_cents)
            )

        denomination_counts: dict[str, int] = {}
        for coin in coin_results:
            denomination_counts[coin.denomination] = (
                denomination_counts.get(coin.denomination, 0) + 1
            )
        total_cents = sum(
            count * CLASS_VALUES_CENTS[denomination]
            for denomination, count in denomination_counts.items()
            if denomination in CLASS_VALUES_CENTS
        )

        return CoinCountResult(
            total_cents=total_cents,
            coins=coin_results,
            annotated_image=cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            denomination_counts=denomination_counts,
        )
