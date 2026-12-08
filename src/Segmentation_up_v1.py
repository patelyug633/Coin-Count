"""Scalable, filterable coin detection pipeline.

Run this file directly to process the folders under ``../dataset/unprocessed``.
Other code can import :class:`CoinDetector` and configure or extend its filters.
"""

from __future__ import annotations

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
        histogram_dir_name: str = "diagnostics/area_histograms",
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
        small_area_outlier_z: float = 3.5,
        small_area_min_ratio: float = 0.125,
        near_box_distance_ratio: float = 0.35,
        filters: Iterable[DetectionFilter] | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.input_dir = Path(input_dir) if input_dir is not None else self.dataset_dir / "unprocessed"
        self.crop_root = self.dataset_dir / crop_dir_name
        self.annotation_root = self.dataset_dir / annotation_dir_name
        self.histogram_root = self.dataset_dir / histogram_dir_name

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
        self.small_area_outlier_z = max(0.0, float(small_area_outlier_z))
        self.small_area_min_ratio = min(1.0, max(0.0, float(small_area_min_ratio)))
        self.near_box_distance_ratio = max(0.0, float(near_box_distance_ratio))
        self._active_source_path: Path | None = None

        # Filters run in order: suppress nested boxes, remove extreme small
        # area outliers, then resolve nearby detections by circle score.
        self.filters: list[DetectionFilter] = [
            self.filter_nested_boxes,
            self.filter_small_area_outliers,
            self.filter_nearby_boxes,
        ]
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

    def filter_small_area_outliers(
        self, detections: Sequence[Detection]
    ) -> list[Detection]:
        """Save an area histogram and remove only extreme small outliers.

        A box must be both a strong lower-tail outlier and smaller than
        ``small_area_min_ratio`` of the median area. This avoids deleting an
        entire legitimate group of smaller coins.
        """
        detections = list(detections)
        positive = [detection for detection in detections if detection.area > 0]
        if len(positive) < 5:
            self._save_area_histogram(positive, None)
            return detections

        log_areas = np.log10([detection.area for detection in positive])
        median_log_area = float(np.median(log_areas))
        median_area = 10 ** median_log_area
        mad = float(np.median(np.abs(log_areas - median_log_area)))
        ratio_cutoff = median_area * self.small_area_min_ratio

        if mad > 0:
            robust_scale = 1.4826 * mad
            outlier_cutoff_log = median_log_area - self.small_area_outlier_z * robust_scale
            outliers = {
                detection for detection in positive
                if np.log10(detection.area) < outlier_cutoff_log
                and detection.area < ratio_cutoff
            }
        else:
            # If most boxes have identical areas, MAD is zero. Require a
            # large ratio difference (8x by default) to flag any box.
            outlier_cutoff_log = np.log10(ratio_cutoff) if ratio_cutoff > 0 else None
            outliers = {
                detection for detection in positive
                if ratio_cutoff > 0 and detection.area < ratio_cutoff
            }

        self._save_area_histogram(positive, outlier_cutoff_log)
        if not outliers:
            return detections
        return [detection for detection in detections if detection not in outliers]

    def filter_nearby_boxes(
        self, detections: Sequence[Detection]
    ) -> list[Detection]:
        """Suppress nearby duplicate detections, keeping the higher score.

        Center distance is compared with the average box side length, so the
        rule scales with the detected coin size. Ties favor the larger box.
        """
        ordered = sorted(
            detections,
            key=lambda detection: (detection.score, detection.area),
            reverse=True,
        )
        kept: list[Detection] = []

        for candidate in ordered:
            x1, y1, x2, y2 = candidate.box
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            candidate_size = np.sqrt(candidate.area)
            too_close = False

            for accepted in kept:
                ax1, ay1, ax2, ay2 = accepted.box
                accepted_center_x = (ax1 + ax2) / 2
                accepted_center_y = (ay1 + ay2) / 2
                accepted_size = np.sqrt(accepted.area)
                center_distance = np.hypot(
                    center_x - accepted_center_x,
                    center_y - accepted_center_y,
                )
                allowed_distance = self.near_box_distance_ratio * (
                    candidate_size + accepted_size
                ) / 2

                if center_distance < allowed_distance:
                    too_close = True
                    break

            if not too_close:
                kept.append(candidate)

        return kept

    def _save_area_histogram(
        self,
        detections: Sequence[Detection],
        outlier_cutoff_log: float | None,
    ) -> None:
        """Write a simple area histogram image using OpenCV only."""
        if self._active_source_path is None:
            return

        source_path = self._active_source_path
        output_dir = self.histogram_root / source_path.parent.name
        output_dir.mkdir(parents=True, exist_ok=True)
        canvas = np.full((560, 900, 3), 255, dtype=np.uint8)
        left, top, right, bottom = 85, 75, 850, 470
        cv2.putText(canvas, "Bounding-box area histogram", (left, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
        cv2.line(canvas, (left, top), (left, bottom), (40, 40, 40), 2)
        cv2.line(canvas, (left, bottom), (right, bottom), (40, 40, 40), 2)
        cv2.putText(canvas, "Count", (18, top - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Box area (pixels, logarithmic scale)",
                    (left + 145, 525), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (40, 40, 40), 1, cv2.LINE_AA)

        values = np.log10([d.area for d in detections if d.area > 0])
        if values.size:
            bins = min(20, max(5, int(np.ceil(np.sqrt(values.size)))) )
            counts, edges = np.histogram(values, bins=bins)
            max_count = max(1, int(counts.max()))
            chart_width = right - left
            chart_height = bottom - top
            span = max(float(edges[-1] - edges[0]), 1e-9)
            for index, count in enumerate(counts):
                x_start = left + int((edges[index] - edges[0]) / span * chart_width)
                x_end = left + int((edges[index + 1] - edges[0]) / span * chart_width)
                y = bottom - int(count / max_count * (chart_height - 20))
                color = (190, 200, 210)
                if (
                    outlier_cutoff_log is not None
                    and edges[index + 1] <= outlier_cutoff_log
                ):
                    color = (80, 160, 220)
                cv2.rectangle(canvas, (x_start + 1, y), (max(x_start + 2, x_end - 1), bottom - 1),
                              color, -1)

            for tick in np.linspace(edges[0], edges[-1], num=min(5, bins + 1)):
                x = left + int((tick - edges[0]) / span * chart_width)
                area_label = f"{10 ** tick:.0f}"
                cv2.line(canvas, (x, bottom), (x, bottom + 5), (40, 40, 40), 1)
                cv2.putText(canvas, area_label, (max(left, x - 20), bottom + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)

            if outlier_cutoff_log is not None:
                x = left + int((outlier_cutoff_log - edges[0]) / span * chart_width)
                cv2.line(canvas, (x, top), (x, bottom), (0, 0, 180), 2)
                cv2.putText(canvas, "small-outlier cutoff", (min(right - 160, x + 5), top + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "No valid boxes", (left + 20, top + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 1, cv2.LINE_AA)

        output_path = output_dir / f"{source_path.stem}_areas.png"
        cv2.imwrite(str(output_path), canvas)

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
        self._active_source_path = image_path
        detections = self.detect(image)
        detections = self.apply_filters(detections)
        final_index = self.save_outputs(image, detections, image_path, start_index)
        self._active_source_path = None
        print(f"Total detections: {final_index - max(0, start_index)}")
        return final_index

    def process_folder(self, folder: str | Path, start_index: int = 0) -> int:
        """Process supported image files directly inside one folder."""
        folder = Path(folder)
        if not folder.is_dir():
            print(f"Not a folder: {folder}")
            return max(0, start_index)

        index = max(0, start_index)
        for image_path in sorted(folder.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }:
                index = self.process_image(image_path, index)
        return index

    def run(self) -> None:
        """Process supported image files under each input subfolder."""
        if not self.input_dir.exists():
            print(f"Input directory does not exist: {self.input_dir}")
            return

        # Support both a folder containing images and the original layout of
        # an input root containing one subfolder per coin set.
        direct_images = any(
            item.is_file() and item.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }
            for item in self.input_dir.iterdir()
        )
        if direct_images:
            self.process_folder(self.input_dir)

        for folder in sorted(self.input_dir.iterdir()):
            if folder.is_dir():
                self.process_folder(folder)


if __name__ == "__main__":
    CoinDetector().run()
