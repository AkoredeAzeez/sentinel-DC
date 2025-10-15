"""
Utilities for transforming and drawing pose keypoints (COCO-17 format).
"""
from typing import List, Tuple, Optional
import numpy as np
import cv2

# COCO 17 keypoint skeleton pairs
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 6),(5,11),(6,12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]


def transform_keypoints(
    keypoints: Optional[np.ndarray], 
    bbox: Tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """Transform keypoints from crop space to frame coordinates.

    Args:
        keypoints: Array of shape (N, 2) or (N, 3) where N=17.
                  Columns are [x, y] or [x, y, confidence].
                  Can be normalized (0-1) or in crop coordinates.
        bbox: Tuple (x, y, w, h) - top-left corner and size in frame coords.

    Returns:
        Transformed keypoints array with same shape as input, or None.
    """
    if keypoints is None or keypoints.size == 0:
        return keypoints
    
    keypoints = np.asarray(keypoints, dtype=np.float32)
    x, y, w, h = bbox
    k = keypoints.copy()
    
    # Check if normalized (values in [0, 1])
    if k[:, :2].max() <= 1.0:
        k[:, 0] = k[:, 0] * w + x
        k[:, 1] = k[:, 1] * h + y
    else:
        k[:, 0] += x
        k[:, 1] += y
    
    return k


def draw_skeleton(
    frame: np.ndarray,
    keypoints: Optional[np.ndarray],
    confs: Optional[List[float]] = None,
    conf_thresh: float = 0.5,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    radius: int = 4
) -> np.ndarray:
    """Draw skeleton on frame using COCO-17 connectivity.

    Args:
        frame: Image array to draw on (modified in-place).
        keypoints: Array of shape (17, 2) or (17, 3) with [x, y] or [x, y, conf].
        confs: Optional confidence scores if not in keypoints array.
        conf_thresh: Minimum confidence threshold to draw keypoints/bones.
        color: BGR color tuple for drawing.
        thickness: Line thickness for skeleton bones.
        radius: Radius for keypoint circles.

    Returns:
        Modified frame with skeleton drawn.
    """
    if keypoints is None or keypoints.size == 0:
        return frame
    
    k = np.asarray(keypoints, dtype=np.float32)
    if k.shape[0] != 17 or k.shape[1] < 2:
        return frame

    # Extract or create confidence values
    if k.shape[1] >= 3:
        conf = k[:, 2]
    elif confs is not None:
        conf = np.asarray(confs, dtype=np.float32)
    else:
        conf = np.ones(17, dtype=np.float32)

    # Draw bones first (so keypoints appear on top)
    for idx_a, idx_b in COCO_SKELETON:
        if conf[idx_a] >= conf_thresh and conf[idx_b] >= conf_thresh:
            pt_a = (int(k[idx_a, 0]), int(k[idx_a, 1]))
            pt_b = (int(k[idx_b, 0]), int(k[idx_b, 1]))
            cv2.line(frame, pt_a, pt_b, color, thickness, cv2.LINE_AA)

    # Draw keypoints on top
    for i in range(17):
        if conf[i] >= conf_thresh:
            center = (int(k[i, 0]), int(k[i, 1]))
            cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)

    return frame