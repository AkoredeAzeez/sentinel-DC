from typing import Any, Dict, List, Tuple
from collections import defaultdict

import cv2
from cv2.typing import MatLike
import numpy as np

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from .timer import Timer

Velocity = Tuple[float, float]

class SuddenMovementDetector(BaseDetector):
    def __init__(self, config: Dict[str, Any], timer: Timer):
        super().__init__(config, timer)
        self.cfg = config.get('sudden_movement', {})
        if not self.cfg:
            raise Warning("SuddenMovementDetector configuration missing 'sudden_movement' section.")

        self.normal_window_sec = self.cfg.get('normal_window_sec', 2.0)
        self.sudden_window_sec = self.cfg.get('sudden_window_sec', 0.5)
        self.normalized_threshold = self.cfg.get('normalized_threshold', 1.5)
        self.stationary_threshold = self.cfg.get('stationary_threshold', 5)
        self.grace_period_sec = self.cfg.get('grace_period_sec', 0.5)
        
        # Depth-aware settings
        self.use_real_world_velocities = self.cfg.get('use_real_world_velocities', self.depth_enabled)
        if self.use_real_world_velocities:
            self.stationary_threshold_mps = self.cfg.get('stationary_threshold_mps', 0.5)  # m/s

        self.position_history = defaultdict(list)
        self.depth_history = defaultdict(list)
        self.min_positions = self.timer.seconds_to_frames(
            self.normal_window_sec + self.sudden_window_sec
        )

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
            
            _, last_x, last_y, _ = positions[-1]
            normal_velocity, sudden_velocity, velocity_difference = self._calculate_velocities(track_id, positions)
            overlay_data.append((sudden_velocity, normal_velocity, last_x, last_y))

            normal_speed, sudden_speed, speed_diff = map(lambda v: (v[0]**2 + v[1]**2)**0.5,
                                                        [normal_velocity, sudden_velocity, velocity_difference])
            
            # Use appropriate thresholds based on velocity mode
            if self.use_real_world_velocities:
                stationary_thresh = self.stationary_threshold_mps
                speed_unit = "m/s"
            else:
                stationary_thresh = self.stationary_threshold
                speed_unit = "px/s"
            
            if normal_speed < stationary_thresh:
                is_sudden = sudden_speed > stationary_thresh
                confidence = min(1.0, speed_diff / stationary_thresh)
                description = f"Person#{track_id} has started moving suddenly ({sudden_speed:.1f}{speed_unit})."
            else:
                is_sudden = speed_diff / normal_speed > self.normalized_threshold
                confidence = min(1.0, speed_diff / (3*normal_speed))
                description = f"Person#{track_id} has changed velocity suddenly ({speed_diff:.1f}{speed_unit} change)."

            if is_sudden:                
                events.append(DetectionEvent(
                    event_type=EventType.SUDDEN_MOVEMENT.value,
                    confidence=confidence,
                    track_ids=[track_id],
                    description=description,
                    detected=is_sudden,
                    timestamp=self.timer.time(),
                    metadata={
                        'sudden_velocity': sudden_velocity,
                        'normal_velocity': normal_velocity,
                        'velocity_difference': velocity_difference,
                        'sudden_speed': sudden_speed,
                        'normal_speed': normal_speed,
                        'speed_difference': speed_diff,
                        'speed_unit': speed_unit,
                        'use_real_world_velocities': self.use_real_world_velocities,
                        'position_count': len(positions),
                    }
                ))
        
        def debug_overlay(frame: MatLike) -> MatLike:
            velocity_scale = 1.0
            overlay = frame.copy()
            
            for sudden_velocity, normal_velocity, x, y in overlay_data:
                center = (int(x), int(y))
                normal_tip = (int(x + normal_velocity[0]*velocity_scale), int(y + normal_velocity[1]*velocity_scale))
                sudden_tip = (int(x + sudden_velocity[0]*velocity_scale), int(y + sudden_velocity[1]*velocity_scale))
                cv2.arrowedLine(overlay, center, sudden_tip,
                                (0, 0, 255), 2, tipLength=0.3)
                cv2.arrowedLine(overlay, center, normal_tip,
                                (0, 255, 0), 2, tipLength=0.3)
                cv2.arrowedLine(overlay, normal_tip, sudden_tip,
                                (255, 0, 0), 2, tipLength=0.3)
            
            alpha = 0.3
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            return frame
        self.debug_overlay = debug_overlay
            
        return events
    
    def _trim_position_history(self):
        cutoff_frame = self.timer.frame - self.timer.seconds_to_frames(
            self.normal_window_sec + self.sudden_window_sec + self.grace_period_sec
        )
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
            if self.use_real_world_velocities and self.depth_estimator:
                depth_est = self.get_depth_estimate(tracked_object)
            
            self.position_history[track_id].append((self.timer.frame, x, y, depth_est))
    
    def _calculate_velocities(self, track_id: int, positions: List[Tuple]) -> Tuple[Velocity, Velocity, Velocity]:
        sudden_frames = self.timer.seconds_to_frames(self.sudden_window_sec)
        
        normal_positions = positions[:-sudden_frames] if len(positions) > sudden_frames else positions[:len(positions)//2]
        sudden_positions = positions[-sudden_frames:] if len(positions) > sudden_frames else positions[len(positions)//2:]
        
        normal_velocity = self._calculate_velocity(track_id, normal_positions)
        sudden_velocity = self._calculate_velocity(track_id, sudden_positions)
        
        velocity_difference = (sudden_velocity[0] - normal_velocity[0],
                            sudden_velocity[1] - normal_velocity[1])
        
        return normal_velocity, sudden_velocity, velocity_difference
        
    def _calculate_velocity(self, track_id: int, positions: List[Tuple]) -> Tuple[float, float]:
        if len(positions) < 2:
            return (0.0, 0.0)
        
        if self.use_real_world_velocities and len(positions[0]) > 3:
            # Calculate velocity in world coordinates
            world_positions = []
            timestamps = []
            
            for frame, x, y, depth_est in positions:
                timestamps.append(self.timer.frames_to_seconds(frame))
                if depth_est and self.scale_normalizer:
                    wx, wy = self.scale_normalizer.normalize_position((x, y), depth_est)
                    world_positions.append((wx, wy))
                else:
                    # Fallback to pixel coordinates
                    world_positions.append((x, y))
            
            # Calculate velocity from world positions
            start_time = timestamps[0]
            end_time = timestamps[-1]
            time_diff = end_time - start_time
            
            if time_diff <= 0:
                return (0.0, 0.0)
                
            start_pos = world_positions[0]
            end_pos = world_positions[-1]
            
            vel_x = (end_pos[0] - start_pos[0]) / time_diff
            vel_y = (end_pos[1] - start_pos[1]) / time_diff
            
            return (vel_x, vel_y)
        else:
            # Calculate velocity in pixel coordinates
            start_frame, start_x, start_y, _ = positions[0]
            end_frame, end_x, end_y, _ = positions[-1]
            
            frame_diff = max(1, end_frame - start_frame)
            time_diff = self.timer.frames_to_seconds(frame_diff)
            dx = end_x - start_x
            dy = end_y - start_y

            vel_x = dx / time_diff if time_diff > 0 else 0
            vel_y = dy / time_diff if time_diff > 0 else 0
            
            return (vel_x, vel_y)