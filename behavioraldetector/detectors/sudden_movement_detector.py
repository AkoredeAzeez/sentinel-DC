from typing import Any, Dict, List, Tuple
from collections import defaultdict

import cv2
from cv2.typing import MatLike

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

        self.position_history = defaultdict(list)
        self.min_positions = self.timer.seconds_to_frames(
            self.normal_window_sec + self.sudden_window_sec
        )

    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        self._trim_position_history()
        self._update_position_history(tracked_objects)
        
        events = []
        self.debug_overlay = None
        overlay_data = []
        for track_id, positions in self.position_history.items():
            if len(positions) < self.min_positions + self.timer.seconds_to_frames(self.grace_period_sec):
                continue
            
            _, last_x, last_y = positions[-1]
            normal_velocity, sudden_velocity, velocity_difference = self._calculate_velocities(positions)
            overlay_data.append((sudden_velocity, normal_velocity, last_x, last_y))

            normal_speed, sudden_speed, speed_diff = map(lambda v: (v[0]**2 + v[1]**2)**0.5,
                                                        [normal_velocity, sudden_velocity, velocity_difference])
            
            if normal_speed < self.stationary_threshold:
                is_sudden = sudden_speed > self.stationary_threshold
                confidence = min(1.0, speed_diff / self.stationary_threshold)
                description = f"Person#{track_id} has started moving suddenly."
            else:
                is_sudden = speed_diff / normal_speed > self.normalized_threshold
                confidence = min(1.0, speed_diff / (3*normal_speed))
                description = f"Person#{track_id} has changed velocity suddenly."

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
    
    def _calculate_velocities(self, positions: List[Tuple[int, float, float]]) -> Tuple[Velocity, Velocity, Velocity]:
        sudden_frames = self.timer.seconds_to_frames(self.sudden_window_sec)
        
        normal_positions = positions[:-sudden_frames]
        sudden_positions = positions[-sudden_frames:]
        
        normal_velocity = self._calculate_velocity(normal_positions)
        sudden_velocity = self._calculate_velocity(sudden_positions)
        
        velocity_difference = (sudden_velocity[0] - normal_velocity[0],
                            sudden_velocity[1] - normal_velocity[1])
        
        return normal_velocity, sudden_velocity, velocity_difference
        
    def _calculate_velocity(self, positions: List[Tuple[int, float, float]]) -> Tuple[float, float]:
        if len(positions) < 2:
            return (0.0, 0.0)
        
        start_frame, start_x, start_y = positions[0]
        end_frame, end_x, end_y = positions[-1]
        
        frame_diff = max(1, end_frame - start_frame)
        time_diff = self.timer.frames_to_seconds(frame_diff)
        dx = end_x - start_x
        dy = end_y - start_y

        vel_x = dx / time_diff if time_diff > 0 else 0
        vel_y = dy / time_diff if time_diff > 0 else 0
        
        return (vel_x, vel_y)