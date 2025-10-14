"""
Utilities for transforming and drawing pose keypoints (COCO-17 format).
"""
from typing import List, Tuple
import numpy as np

# COCO 17 keypoint skeleton pairs
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 6), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]


def transform_keypoints(keypoints: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Transform keypoints from crop space (x,y) to frame coordinates using bbox (x,y,w,h).

    Args:
        keypoints: np.ndarray shape (N,2) or (N,3) where N=17
        bbox: (x, y, w, h) - top-left + size in frame coords

    Returns:
        np.ndarray of same shape as input with transformed x,y coords
    """
    if keypoints is None:
        return None
    keypoints = np.asarray(keypoints)
    if keypoints.size == 0:
        return keypoints
    x, y, w, h = bbox
    # If keypoints are normalized (0-1), scale by bbox
    if keypoints.max() <= 1.0:
        k = keypoints.copy()
        k[:, 0] = k[:, 0] * w + x
        k[:, 1] = k[:, 1] * h + y
        return k
    else:
        k = keypoints.copy()
        k[:, 0] = k[:, 0] + x
        k[:, 1] = k[:, 1] + y
        return k


def draw_skeleton(frame, keypoints: np.ndarray, confs: List[float] = None, conf_thresh: float = 0.3,
                  color=(0, 255, 0), thickness: int = 2, radius: int = 3):
    """Draw skeleton on frame using COCO skeleton connectivity.

    keypoints shape: (17,2) or (17,3) [x,y,(conf)]
    """
    import cv2
    if keypoints is None or keypoints.size == 0:
        return frame
    k = np.asarray(keypoints).copy()
    if k.shape[1] < 2:
        return frame

    # Extract confidences if present
    conf = None
    if k.shape[1] >= 3:
        conf = k[:, 2]
    elif confs is not None:
        conf = np.asarray(confs)
    else:
        conf = np.ones((k.shape[0],), dtype=float)

    # Draw bones
    for a, b in COCO_SKELETON:
        if conf[a] < conf_thresh or conf[b] < conf_thresh:
            continue
        xa, ya = int(k[a, 0]), int(k[a, 1])
        xb, yb = int(k[b, 0]), int(k[b, 1])
        cv2.line(frame, (xa, ya), (xb, yb), color, thickness)

    # Draw keypoints
    for i in range(k.shape[0]):
        if conf[i] < conf_thresh:
            continue
        xi, yi = int(k[i, 0]), int(k[i, 1])
        cv2.circle(frame, (xi, yi), radius, color, -1)

    return frame
