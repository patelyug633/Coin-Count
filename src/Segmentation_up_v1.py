"""Scalable, filterable coin detection pipeline.

Run this file directly to process the folders under ``../dataset/unprocessed``.
Other code can import :class:`CoinDetector` and configure or extend its filters.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np


Box = tuple[int, int, int, int]
DetectionFilter = Callable[[Sequence["Detection"]], Iterable["Detection"]]


@dataclass(frozen=True)
class Detection:
    """One validated circle detection mapped to source-image coordinates."""

    box: Box
    score: float
    pyramid_level: int

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.box
        return max(0, x2 - x1) * max(0, y2 - y1)


class CoinDetector:
    """Detect, filter, crop, and annotate coins.

    Detection, validation, filtering, and output are separate methods. Add
    filter callables with ``add_filter`` or subclass a stage to extend the
    pipeline without changing the other stages.
    """

    def __init__(
        self,
        dataset_dir: str | Path = "../dataset",
        input_dir: str | Path | None = None,
        crop_dir_name: str = "Labeled",
        annotation_dir_name: str = "origin",
        pyramid_levels: int = 6,
        hough_dp: float = 1.2,
        hough_min_dist: int = 110,
        hough_param1: float = 100,
        hough_param2: float = 55,
        hough_min_radius: int = 25,
        hough_max_radius: int = 95,
        circle_edge_tolerance: float = 3.5,
        circle_min_edge_support: float = 0.65,
        circle_radius_variation: int = 4,
        filters: Iterable[DetectionFilter] | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.input_dir = Path(input_dir) if input_dir is not None else self.dataset_dir / "unprocessed"
        self.crop_root = self.dataset_dir / crop_dir_name
        self.annotation_root = self.dataset_dir / annotation_dir_name

        self.pyramid_levels = max(1, int(pyramid_levels))
        self.hough_dp = hough_dp
        self.hough_min_dist = hough_min_dist
        self.hough_param1 = hough_param1
        self.hough_param2 = hough_param2
        self.hough_min_radius = hough_min_radius
        self.hough_max_radius = hough_max_radius
        self.circle_edge_tolerance = circle_edge_tolerance
        self.circle_min_edge_support = circle_min_edge_support
        self.circle_radius_variation = circle_radius_variation

        # The first filtering stage reproduces Segmentation_up.py's nested
        # box suppression. Additional filters can be appended in order.
        self.filters: list[DetectionFilter] = [self.filter_nested_boxes]
        if filters:
            self.filters.extend(filters)

    def add_filter(self, detection_filter: DetectionFilter) -> "CoinDetector":
        """Append a filter that accepts detections and returns kept detections."""
        self.filters.append(detection_filter)
        return self

    def detect_hough_boxes(self, image: np.ndarray) -> list[Box]:
        """Run Hough circle detection and return clipped boxes for the image."""
        if image is None or image.size == 0:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.hough_dp,
            minDist=self.hough_min_dist,
            param1=self.hough_param1,
            param2=self.hough_param2,
            minRadius=self.hough_min_radius,
            maxRadius=self.hough_max_radius,
        )
        if circles is None:
            return []

        image_height, image_width = image.shape[:2]
        boxes: list[Box] = []
        for x, y, radius in np.rint(circles[0]).astype(np.int32):
            x1 = max(0, int(x - radius))
            y1 = max(0, int(y - radius))
            x2 = min(image_width, int(x + radius))
            y2 = min(image_height, int(y + radius))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        return boxes

    def validate_circle(self, crop: np.ndarray) -> tuple[bool, float, float]:
        """Score edge support around the crop's estimated circular boundary."""
        if crop is None or crop.size == 0:
            return False, 0.0, 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.6)
        edges = cv2.Canny(blurred, 100, 200)
        height, width = gray.shape
        center_x = (width - 1) / 2
        center_y = (height - 1) / 2
        base_radius = min(width, height) / 2
        distance_map = cv2.distanceTransform(
            cv2.bitwise_not(edges), cv2.DIST_L2, 3
        )

        best_score = 0.0
        best_radius = base_radius
        start_radius = max(1, int(base_radius - self.circle_radius_variation))
        end_radius = int(base_radius + self.circle_radius_variation)

        for radius in range(start_radius, end_radius + 1):
            supported = 0
            total = 0
            for angle in range(0, 360, 2):
                theta = np.deg2rad(angle)
                x = int(round(center_x + radius * np.cos(theta)))
                y = int(round(center_y + radius * np.sin(theta)))
                if 0 <= x < width and 0 <= y < height:
                    total += 1
                    if distance_map[y, x] <= self.circle_edge_tolerance:
                        supported += 1

            if total:
                score = supported / total
                if score > best_score:
                    best_score = score
                    best_radius = radius

        return (
            best_score >= self.circle_min_edge_support,
            best_score,
            best_radius,
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect and circle-validate candidates across the image pyramid."""
        if image is None or image.size == 0:
            return []

        original_height, original_width = image.shape[:2]
        pyramid_image = image.copy()
        detections: list[Detection] = []

        for level in range(self.pyramid_levels):
            level_height, level_width = pyramid_image.shape[:2]
            scale_x = original_width / level_width
            scale_y = original_height / level_height

            for box in self.detect_hough_boxes(pyramid_image):
                x1, y1, x2, y2 = box
                candidate_crop = pyramid_image[y1:y2, x1:x2]
                is_circle, score, _ = self.validate_circle(candidate_crop)
                if not is_circle:
                    continue

                source_box = (
                    max(0, int(round(x1 * scale_x))),
                    max(0, int(round(y1 * scale_y))),
                    min(original_width, int(round(x2 * scale_x))),
                    min(original_height, int(round(y2 * scale_y))),
                )
                if source_box[2] > source_box[0] and source_box[3] > source_box[1]:
                    detections.append(Detection(source_box, score, level))

            if level + 1 < self.pyramid_levels:
                pyramid_image = cv2.pyrDown(pyramid_image)

        return detections

    @staticmethod
    def filter_nested_boxes(detections: Sequence[Detection]) -> list[Detection]:
        """Drop inner details and duplicate boxes, keeping larger detections."""
        ordered = sorted(detections, key=lambda detection: detection.area, reverse=True)
        accepted: list[Detection] = []
        seen: set[Box] = set()

        for detection in ordered:
            box = detection.box
            if box in seen:
                continue

            x1, y1, x2, y2 = box
            box_area = detection.area
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            nested = False

            for outer_detection in accepted:
                ox1, oy1, ox2, oy2 = outer_detection.box
                outer_area = outer_detection.area
                fully_contained = (
                    ox1 <= x1 and oy1 <= y1 and ox2 >= x2 and oy2 >= y2
                )
                near_contained = (
                    outer_area > 0
                    and box_area <= outer_area * 0.75
                    and ox1 <= center_x <= ox2
                    and oy1 <= center_y <= oy2
                )
                if fully_contained or near_contained:
                    nested = True
                    break

            if not nested:
                accepted.append(detection)
                seen.add(box)

        return accepted

    def apply_filters(self, detections: Sequence[Detection]) -> list[Detection]:
        """Apply registered filter stages sequentially."""
        filtered = list(detections)
        for detection_filter in self.filters:
            filtered = list(detection_filter(filtered))
        return filtered

    def save_outputs(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        source_path: str | Path,
        start_index: int = 0,
    ) -> int:
        """Save clean crops and an annotated source image; return final index."""
        source_path = Path(source_path)
        crop_dir = self.crop_root / source_path.parent.name
        annotation_dir = self.annotation_root / source_path.parent.name
        crop_dir.mkdir(parents=True, exist_ok=True)
        annotation_dir.mkdir(parents=True, exist_ok=True)

        clean_image = image.copy()
        annotated_image = image.copy()
        index = max(0, start_index)

        for detection in detections:
            x1, y1, x2, y2 = detection.box
            crop = clean_image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            index += 1
            crop_path = crop_dir / f"Coin{index}.jpg"
            if not cv2.imwrite(str(crop_path), crop):
                print(f"Could not save crop: {crop_path}")

            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            print(f"Detected {index}: Score={detection.score:.3f}, Box={detection.box}")

        annotation_path = annotation_dir / source_path.name
        if not cv2.imwrite(str(annotation_path), annotated_image):
            print(f"Could not save annotated image: {annotation_path}")

        return index

    def process_image(self, image_path: str | Path, start_index: int = 0) -> int:
        """Run the complete pipeline for one source image."""
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Could not load image: {image_path}")
            return max(0, start_index)

        print(f"Processing {image_path}")
        detections = self.detect(image)
        detections = self.apply_filters(detections)
        final_index = self.save_outputs(image, detections, image_path, start_index)
        print(f"Total detections: {final_index - max(0, start_index)}")
        return final_index

    def run(self) -> None:
        """Process supported image files under each input subfolder."""
        if not self.input_dir.exists():
            print(f"Input directory does not exist: {self.input_dir}")
            return

        for folder in sorted(self.input_dir.iterdir()):
            if not folder.is_dir():
                continue
            index = 0
            for image_path in sorted(folder.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg"}:
                    index = self.process_image(image_path, index)


if __name__ == "__main__":
    CoinDetector().run()
