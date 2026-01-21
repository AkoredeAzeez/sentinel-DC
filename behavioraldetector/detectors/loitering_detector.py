#loitering
from collections import defaultdict
from typing import Any, Dict, List

import cv2
from cv2.typing import MatLike
import numpy as np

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
        
        # Depth-aware settings
        self.use_real_world_distances = self.cfg.get('use_real_world_distances', self.depth_enabled)
        if self.use_real_world_distances:
            self.min_spatial_threshold_m = self.cfg.get('min_spatial_threshold_m', 2.0)  # meters
            self.max_spatial_threshold_m = self.cfg.get('max_spatial_threshold_m', 5.0)  # meters

        self.position_history = defaultdict(list)
        self.depth_history = defaultdict(list)  # Store depth estimates
        self.min_positions = self.timer.seconds_to_frames(self.temporal_threshold_sec)

    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        # Filter to only analyze humans (class 0)
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        self._trim_position_history()
        self._update_position_history(human_objects)
        
        events = []
        self.debug_overlay = None
        overlay_data = []
        for track_id, positions in self.position_history.items():
            if len(positions) < self.min_positions + self.timer.seconds_to_frames(self.grace_period_sec):
                continue

            max_dist, avg_x, avg_y, dist_unit = self._calculate_max_distance(track_id, positions)
            
            # Use appropriate thresholds based on distance mode
            if self.use_real_world_distances:
                min_thresh = self.min_spatial_threshold_m
                max_thresh = self.max_spatial_threshold_m
                unit_str = "m"
            else:
                min_thresh = self.min_spatial_threshold_px
                max_thresh = self.max_spatial_threshold_px
                unit_str = "px"
                
            is_loitering = min_thresh <= max_dist <= max_thresh
            
            if is_loitering:
                confidence = max(0, 1 - max_dist / max_thresh)
                if len(positions) > self.min_positions:
                    time_description = f"a while"
                else:
                    time_description = f"~{self.timer.frames_to_seconds(len(positions)):.2f}s"
                
                overlay_data.append((avg_x, avg_y, max_dist, track_id))
                
                events.append(DetectionEvent(
                    event_type=EventType.LOITERING.value,
                    confidence=confidence,
                    track_ids=[track_id],
                    description=f"Person#{track_id} has been within {max_dist:.1f}{unit_str} for {time_description}.",
                    detected=is_loitering,
                    timestamp=self.timer.time(),
                    metadata={
                        'max_dist': max_dist,
                        'dist_unit': dist_unit,
                        'min_spatial_threshold': min_thresh,
                        'max_spatial_threshold': max_thresh,
                        'temporal_threshold_sec': self.temporal_threshold_sec,
                        'position_count': len(positions),
                        'use_real_world_distances': self.use_real_world_distances
                    }
                ))
        
        def debug_overlay(frame: MatLike) -> MatLike:
            overlay = frame.copy()
            for avg_x, avg_y, max_dist, track_id in overlay_data:
                center = (int(avg_x), int(avg_y))
                
                # Draw circles showing movement bounds
                cv2.circle(overlay, center, int(self.min_spatial_threshold_px), (0, 255, 255), 2)
                cv2.circle(overlay, center, int(self.max_spatial_threshold_px), (0, 255, 0), 2)
                cv2.circle(overlay, center, int(max_dist), (255, 0, 0), 3)
                
                # Draw circle around loitering person
                circle_radius = 45
                cv2.circle(overlay, center, circle_radius, (0, 0, 255), 3)
                
                # Draw "LOITERING" label above the circle
                label_text = "LOITERING"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                font_thickness = 2
                text_size = cv2.getTextSize(label_text, font, font_scale, font_thickness)[0]
                text_x = center[0] - text_size[0] // 2
                text_y = center[1] - circle_radius - 10
                
                # Draw background rectangle for text visibility
                cv2.rectangle(overlay, 
                             (text_x - 5, text_y - text_size[1] - 5),
                             (text_x + text_size[0] + 5, text_y + 5),
                             (0, 0, 255), -1)
                cv2.putText(overlay, label_text, (text_x, text_y),
                           font, font_scale, (255, 255, 255), font_thickness)
            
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
                pos for pos in self.position_history[track_id]
                if pos[0] >= cutoff_frame  # pos[0] is frame number
            ]
    
    def _update_position_history(self, tracked_objects: List[TrackedObject]):
        for tracked_object in tracked_objects:
            track_id = int(tracked_object['track_id'])
            t,l,b,r = tracked_object["tlbr"]
            x = (l + r) / 2
            y = (t + b) / 2
            
            # Get depth estimate if available
            depth_est = None
            if self.use_real_world_distances and self.depth_estimator:
                depth_est = self.get_depth_estimate(tracked_object)
            
            self.position_history[track_id].append((self.timer.frame, x, y, depth_est))
    
    def _calculate_max_distance(self, track_id: int,
                         positions: List[tuple]) -> tuple[float, float, float, str]:
        """
        Calculate maximum distance from center of positions
        
        Args:
            track_id: Track ID for depth history lookup
            positions: List of (frame, x, y, depth_est) tuples
            
        Returns:
            (max_dist, avg_x, avg_y, unit_str)
        """
        if not positions:
            return 0.0, 0.0, 0.0, "px"
            
        if self.use_real_world_distances and len(positions[0]) > 3:
            # Use real-world coordinates
            world_positions = []
            pixel_positions = []
            
            for frame, x, y, depth_est in positions:
                pixel_positions.append((x, y))
                if depth_est and self.scale_normalizer:
                    wx, wy = self.scale_normalizer.normalize_position((x, y), depth_est)
                    world_positions.append((wx, wy))
                else:
                    # Fallback to pixel coordinates if no depth
                    world_positions.append((x, y))
            
            # Calculate center in world coordinates
            avg_wx = sum(wx for wx, wy in world_positions) / len(world_positions)
            avg_wy = sum(wy for wx, wy in world_positions) / len(world_positions)
            
            # Calculate max distance in world coordinates
            max_dist = 0
            for wx, wy in world_positions:
                dist = ((wx - avg_wx) ** 2 + (wy - avg_wy) ** 2) ** 0.5
                max_dist = max(max_dist, dist)
            
            # Return pixel coordinates for overlay, world distance for logic
            avg_px = sum(x for x, y in pixel_positions) / len(pixel_positions)
            avg_py = sum(y for x, y in pixel_positions) / len(pixel_positions)
            
            return max_dist, avg_px, avg_py, "m"
        else:
            # Use pixel coordinates
            avg_x = sum(x for _, x, y, _ in positions) / len(positions)
            avg_y = sum(y for _, x, y, _ in positions) / len(positions)
            
            max_dist = 0
            for _, x, y, _ in positions:
                dist = ((x - avg_x) ** 2 + (y - avg_y) ** 2) ** 0.5
                max_dist = max(max_dist, dist)
            
            return max_dist, avg_x, avg_y, "px"