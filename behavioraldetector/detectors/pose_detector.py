"""
PoseAnalysisDetector - integrates pose keypoints into BehaviorManager.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List
import time
import numpy as np

from .base_detector import BaseDetector, DetectionEvent, EventType
from pose_pipeline.gait_analyzer import GaitPatternAnalyzer


class PoseAnalysisDetector(BaseDetector):
    def __init__(self, config: Dict[str, Any], timer):
        super().__init__(config, timer)
        self.cfg = config.get('pose', {})
        self.pose_history = defaultdict(lambda: deque(maxlen=self.cfg.get('stride_analysis_window', 30)))
        self.gait_analyzer = GaitPatternAnalyzer(self.cfg)
        self.gait_threshold = self.cfg.get('gait_anomaly_threshold', 0.7)
        self.stance_threshold = self.cfg.get('stance_anomaly_threshold', 0.6)

    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        events = []
        for obj in tracked_objects:
            tid = obj.get('track_id')
            kpts = obj.get('pose_keypoints')
            if tid is None or kpts is None:
                continue
            # Normalize kpts to (17,3)
            k = np.asarray(kpts)
            if k.size == 0:
                continue
            entry = {'keypoints': k, 'timestamp': time.time()}
            self.pose_history[tid].append(entry)

            # Gait analysis
            if len(self.pose_history[tid]) >= self.pose_history[tid].maxlen:
                gait_res = self.gait_analyzer.analyze_gait(tid, list(self.pose_history[tid]))
                if gait_res.get('anomaly_score', 0) > self.gait_threshold:
                    events.append(DetectionEvent(
                        event_type='abnormal_gait',
                        confidence=gait_res.get('anomaly_score', 0.0),
                        track_ids=[tid],
                        description=f"Abnormal gait: {gait_res.get('pattern_type')}",
                        timestamp=time.time(),
                        metadata=gait_res
                    ))

            # Stance analysis on current frame
            stance_res = self.gait_analyzer.analyze_stance(k)
            if stance_res.get('anomaly_score', 0) > self.stance_threshold:
                events.append(DetectionEvent(
                    event_type='suspicious_stance',
                    confidence=stance_res.get('anomaly_score', 0.0),
                    track_ids=[tid],
                    description=f"Suspicious stance: {stance_res.get('stance_type')}",
                    timestamp=time.time(),
                    metadata=stance_res
                ))
        return events
