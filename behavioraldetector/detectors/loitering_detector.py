from collections import defaultdict
from typing import Any, Dict, List

import cv2
from cv2.typing import MatLike

from .timer import Timer
from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject


class LoiteringDetector(BaseDetector):
    def __init__(self, config: Dict[str, Any], timer: Timer):
        super().__init__(config, timer)
        self.cfg = config.get('loiter', {})
        if not self.cfg:
            raise Warning("LoiteringDetector configuration missing 'loiter' section.")

        self.min_spatial_threshold_px = self.cfg.get('min_spatial_threshold_px', 100)
        self.max_spatial_threshold_px = self.cfg.get('max_spatial_threshold_px', 100)
        self.temporal_threshold_sec = self.cfg.get('temporal_threshold_sec', 15)
        self.grace_period_sec = self.cfg.get('grace_period_sec', 1)

        self.position_history = defaultdict(list)
        self.min_positions = self.timer.seconds_to_frames(self.temporal_threshold_sec)

    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        self._trim_position_history()
        self._update_position_history(tracked_objects)
        
        events = []
        self.debug_overlay = None
        overlay_data = []
        for track_id, positions in self.position_history.items():
            if len(positions) < self.min_positions + self.timer.seconds_to_frames(self.grace_period_sec):
                continue

            max_dist, avg_x, avg_y = self._calculate_max_distance(positions)
            overlay_data.append((avg_x, avg_y, max_dist, track_id))
            is_loitering = self.min_spatial_threshold_px <= max_dist <= self.max_spatial_threshold_px
            
            if is_loitering:
                confidence = max(0, 1 - max_dist / self.max_spatial_threshold_px)
                if len(positions) > self.min_positions:
                    time_description = f"a while"
                else:
                    time_description = f"~{self.timer.frames_to_seconds(len(positions)):.2f}s"
                
                events.append(DetectionEvent(
                    event_type=EventType.LOITERING.value,
                    confidence=confidence,
                    track_ids=[track_id],
                    description=f"Person#{track_id} has been within {max_dist:.1f}px for {time_description}.",
                    detected=is_loitering,
                    timestamp=self.timer.time(),
                    metadata={
                        'max_dist_px': max_dist,
                        'min_spatial_threshold_px': self.min_spatial_threshold_px,
                        'max_spatial_threshold_px': self.max_spatial_threshold_px,
                        'temporal_threshold_sec': self.temporal_threshold_sec,
                        'position_count': len(positions),
                    }
                ))
        
        def debug_overlay(frame: MatLike) -> MatLike:
            overlay = frame.copy()
            for avg_x, avg_y, max_dist, track_id in overlay_data:
                cv2.circle(overlay, (int(avg_x), int(avg_y)), int(self.min_spatial_threshold_px), (0, 0, 255), 2)
                cv2.circle(overlay, (int(avg_x), int(avg_y)), int(self.max_spatial_threshold_px), (0, 0, 255), 2)
                cv2.circle(overlay, (int(avg_x), int(avg_y)), int(max_dist), (255, 0, 0), 2)
            alpha = 0.3
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            return frame
        self.debug_overlay = debug_overlay
            
        return events
    
    def _trim_position_history(self):
        temporal_threshold_frames = self.timer.seconds_to_frames(
            self.temporal_threshold_sec + self.grace_period_sec
        )
        cutoff_frame = self.timer.frame - temporal_threshold_frames
        for track_id in self.position_history:
            self.position_history[track_id] = [
                (frame, x, y) for (frame, x, y) in self.position_history[track_id]
                if frame >= cutoff_frame
            ]
    
    def _update_position_history(self, tracked_objects: List[TrackedObject]):
        for tracked_object in tracked_objects:
            track_id = int(tracked_object['track_id'])
            t,l,b,r = tracked_object["tlbr"]
            x = (l + r) / 2
            y = (t + b) / 2
            self.position_history[track_id].append((self.timer.frame, x, y))
    
    def _calculate_max_distance(self,
                         positions: List[tuple[int, float, float]]
                        ) -> tuple[float, float, float]:
        
        avg_x = sum(x for _, x, _ in positions) / len(positions)
        avg_y = sum(y for _, _, y in positions) / len(positions)
        
        max_dist = 0
        for _, x, y in positions:
            dist = ((x - avg_x) ** 2 + (y - avg_y) ** 2) ** 0.5
            if dist > max_dist: max_dist = dist
        
        return max_dist, avg_x, avg_y