"""
Simple gait analyzer utilities (placeholder).
This module provides basic heuristics (stride length estimation, joint angle calc)
The implementation is intentionally small so it can be expanded later.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List
import numpy as np


class GaitPatternAnalyzer:
    def __init__(self, cfg: Dict[str, Any] = None):
        self.cfg = cfg or {}
        self.stride_history = defaultdict(lambda: deque(maxlen=self.cfg.get('stride_history', 64)))
        self.posture_history = defaultdict(lambda: deque(maxlen=self.cfg.get('posture_history', 64)))

    def analyze_gait(self, track_id: int, keypoint_sequence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze sequence of keypoints for gait anomalies.
        Returns a small dict with anomaly_score and pattern_type (simplified).
        """
        # Placeholder heuristic: compute ankle movement range over window
        left_ankles = []
        right_ankles = []
        for entry in keypoint_sequence:
            k = entry.get('keypoints')
            if k is None:
                continue
            # k shape (17,3)
            try:
                left = k[15][:2]  # left ankle index
                right = k[16][:2]
                left_ankles.append(left[0])
                right_ankles.append(right[0])
            except Exception:
                continue

        if not left_ankles or not right_ankles:
            return {'anomaly_score': 0.0, 'pattern_type': 'insufficient_data'}

        # Estimate stride amplitude
        left_range = max(left_ankles) - min(left_ankles)
        right_range = max(right_ankles) - min(right_ankles)
        asymmetry = abs(left_range - right_range) / max(1.0, max(left_range, right_range))

        # Simple anomaly scoring
        anomaly_score = min(1.0, asymmetry * 2.0)
        pattern_type = 'asymmetric_stride' if anomaly_score > 0.3 else 'normal'

        return {'anomaly_score': anomaly_score, 'pattern_type': pattern_type}

    def analyze_stance(self, keypoints) -> Dict[str, Any]:
        # Very simple heuristic: use hip/shoulder vertical alignment to estimate slouch
        try:
            # keypoints: np.array (17,3)
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2.0
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2.0
            # vertical difference
            dy = hips[1] - shoulders[1]
            # larger dy -> more upright
            score = max(0.0, min(1.0, 1.0 - abs(dy) / 100.0))
            anomaly = 1.0 - score
            return {'anomaly_score': anomaly, 'stance_type': 'slouch' if anomaly > 0.4 else 'normal'}
        except Exception:
            return {'anomaly_score': 0.0, 'stance_type': 'insufficient_data'}
