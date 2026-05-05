import numpy as np
import cv2


VISDRONE_COLORS = [
    (0, 255, 0), (0, 200, 0), (0, 150, 255), (255, 100, 0), (255, 0, 0),
    (200, 0, 200), (255, 0, 255), (0, 255, 255), (100, 100, 0), (0, 0, 255),
]

VISDRONE_CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def draw_detections(img, detections, class_names=None, colors=None):
    """
    Draw detection results on an image.

    Args:
        img: numpy array (H, W, 3) BGR
        detections: list of dict with keys: bbox (x1,y1,x2,y2), score, class_id
        class_names: list of class name strings
        colors: list of (R, G, B) tuples
    Returns:
        annotated image (numpy array)
    """
    if class_names is None:
        class_names = VISDRONE_CLASS_NAMES
    if colors is None:
        colors = VISDRONE_COLORS

    img = img.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        score = det["score"]
        cls_id = det["class_id"]
        color = colors[cls_id % len(colors)]

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[cls_id] if cls_id < len(class_names) else cls_id} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img
