"""Run YOLO at several image sizes and return coin boxes in the input image."""

from pathlib import Path

import cv2
from ultralytics import YOLO


# Keep the weights next to this file so the script works from any directory.
MODEL_PATH = Path(__file__).with_name("yolo11n.pt")
model = YOLO(str(MODEL_PATH))


def _box_iou(box_a, box_b):
    """Return how much two (x1, y1, x2, y2) boxes overlap."""
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])

    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union else 0


def img_py(image, confidence=0.10, duplicate_iou=0.5):
    """Detect coins at multiple scales and return unique boxes.

    Args:
        image: An image file path, or an OpenCV image (BGR numpy array).
        confidence: Minimum YOLO confidence for a detection.
        duplicate_iou: Overlap threshold used to merge pyramid duplicates.

    Returns:
        A list of (x1, y1, x2, y2, confidence, class_id) tuples. Coordinates
        are integer pixels in the original image.
    """
    if isinstance(image, (str, Path)):
        original = cv2.imread(str(image))
        if original is None:
            raise ValueError(f"Could not read image: {image}")
    else:
        original = image
        if original is None or not hasattr(original, "shape"):
            raise ValueError("image must be a readable path or an OpenCV image")

    original_h, original_w = original.shape[:2]
    detections = []

    # Larger versions make small coins easier for YOLO to see. Keeping a few
    # scales also helps when coins have different sizes in the photo.
    for scale in (0.75, 1.0, 1.5, 2.0):
        width = max(1, round(original_w * scale))
        height = max(1, round(original_h * scale))
        scaled = cv2.resize(original, (width, height))
        scale_x = width / original_w
        scale_y = height / original_h

        result = model.predict(
            scaled,
            conf=confidence,
            imgsz=1280,
            verbose=False,
        )[0]
        if result.boxes is None:
            continue

        # Convert this scale's boxes back to original-image coordinates.
        for box, score, class_id in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.conf.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
        ):
            x1, y1, x2, y2 = box
            original_box = (
                max(0, min(original_w, round(x1 / scale_x))),
                max(0, min(original_h, round(y1 / scale_y))),
                max(0, min(original_w, round(x2 / scale_x))),
                max(0, min(original_h, round(y2 / scale_y))),
            )
            if original_box[2] <= original_box[0] or original_box[3] <= original_box[1]:
                continue
            detections.append((*original_box, float(score), int(class_id)))

    # Keep the strongest detection and discard overlapping copies from other scales.
    detections.sort(key=lambda item: item[4], reverse=True)
    unique = []
    for detection in detections:
        box = detection[:4]
        same_coin = any(
            detection[5] == kept[5]
            and _box_iou(box, kept[:4]) >= duplicate_iou
            for kept in unique
        )
        if not same_coin:
            unique.append(detection)

    # Show and save the original image with the final boxes drawn on it.
    annotated = original.copy()
    for x1, y1, x2, y2, score, class_id in unique:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"{model.names[class_id]} {score:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.imwrite("output.jpg", annotated)
    cv2.imshow("YOLO coin detections", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return unique

img_py("../dataset/Coins.jpg")