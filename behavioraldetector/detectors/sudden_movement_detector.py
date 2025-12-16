#sudden movement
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
        self.base_speed_change_multiplier = self.cfg.get('base_speed_change_multiplier', 3.5)  # Base multiplier at reference bbox size
        self.grace_period_sec = self.cfg.get('grace_period_sec', 0.5)
        self.base_min_walking_speed = self.cfg.get('base_min_walking_speed', 50)  # ~1.5 m/s in pixels at reference size
        self.min_detectable_speed = self.cfg.get('min_detectable_speed', 5)  # Ignore noise below this (idle movement)
        
        # Bbox size-based threshold adjustment
        self.min_bbox_size = self.cfg.get('min_bbox_size', 50)  # Small bbox (far away)
        self.max_bbox_size = self.cfg.get('max_bbox_size', 300)  # Large bbox (close up)
        self.multiplier_range = self.cfg.get('multiplier_range', 0.5)  # Range around base multiplier
        
        # Size-aware settings
        self.use_size_normalization = self.cfg.get('use_size_normalization', True)
        self.reference_bbox_size = self.cfg.get('reference_bbox_size', 100.0)  # Reference bbox diagonal in pixels
        
        # Depth-aware settings
        self.use_real_world_velocities = self.cfg.get('use_real_world_velocities', self.depth_enabled)
        if self.use_real_world_velocities:
            self.min_detectable_speed_mps = self.cfg.get('min_detectable_speed_mps', 0.1)  # m/s

        self.position_history = defaultdict(list)
        self.depth_history = defaultdict(list)
        self.min_positions = self.timer.seconds_to_frames(
            self.normal_window_sec + self.sudden_window_sec
        )

    def _get_bbox_diagonal(self, tlbr: Tuple[float, float, float, float]) -> float:
        """Calculate the diagonal of a bounding box to estimate object size."""
        t, l, b, r = tlbr
        width = r - l
        height = b - t
        diagonal = np.sqrt(width**2 + height**2)
        return max(diagonal, 1.0)  # Avoid division by zero

    def _get_size_normalization_factor(self, bbox_size: float) -> float:
        """
        Calculate a normalization factor based on bbox size.
        Smaller objects (closer or smaller) get higher velocity requirements.
        Larger objects (farther or bigger) get lower velocity requirements.
        Formula: reference_size / current_size normalizes to reference scale.
        """
        return self.reference_bbox_size / bbox_size

    def _get_distance_based_multiplier(self, bbox_size: float) -> float:
        """
        Calculate adaptive speed change multiplier based on bbox size.
        - Smaller bbox (far away): lower multiplier (easier to detect as sudden)
        - Larger bbox (close): higher multiplier (harder to detect as sudden)
        This compensates for perspective effects where distant objects appear to move slower.
        """
        # Clamp bbox size within configured range
        clamped_size = max(self.min_bbox_size, min(bbox_size, self.max_bbox_size))
        
        # Normalize bbox size to 0-1 range
        size_normalized = (clamped_size - self.min_bbox_size) / (self.max_bbox_size - self.min_bbox_size)
        
        # Calculate multiplier: smaller bbox gets lower multiplier, larger bbox gets higher
        # Linear interpolation from (base - range) to (base + range)
        multiplier = self.base_speed_change_multiplier + (size_normalized - 0.5) * 2 * self.multiplier_range
        
        return multiplier

    def _get_distance_based_walking_speed(self, bbox_size: float) -> float:
        """
        Calculate adaptive minimum walking speed threshold based on bbox size.
        - Smaller bbox (far away): lower threshold
        - Larger bbox (close): higher threshold
        """
        # Clamp bbox size within configured range
        clamped_size = max(self.min_bbox_size, min(bbox_size, self.max_bbox_size))
        
        # Normalize bbox size to 0-1 range
        size_normalized = (clamped_size - self.min_bbox_size) / (self.max_bbox_size - self.min_bbox_size)
        
        # Scale threshold: at min bbox 70% of base, at max bbox 130% of base
        walking_speed = self.base_min_walking_speed * (0.7 + size_normalized * 0.6)
        
        return walking_speed

    def _calculate_avg_bbox_size(self, positions: List[Tuple]) -> float:
        """Calculate average bbox size from position history with bbox data."""
        if not positions or len(positions[0]) < 5:
            return self.reference_bbox_size
        
        sizes = []
        for pos in positions:
            if len(pos) >= 5:
                bbox_diag = pos[4]  # bbox_diagonal stored at index 4
                sizes.append(bbox_diag)
        
        return np.mean(sizes) if sizes else self.reference_bbox_size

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
            
            _, last_x, last_y, _, _ = positions[-1]
            normal_velocity, sudden_velocity, velocity_difference = self._calculate_velocities(track_id, positions)
            overlay_data.append((sudden_velocity, normal_velocity, last_x, last_y))

            # Calculate speeds (magnitude of velocity vectors)
            normal_speed = (normal_velocity[0]**2 + normal_velocity[1]**2)**0.5
            sudden_speed = (sudden_velocity[0]**2 + sudden_velocity[1]**2)**0.5
            
            # Calculate size normalization factor
            avg_bbox_size = self._calculate_avg_bbox_size(positions)
            size_norm_factor = self._get_size_normalization_factor(avg_bbox_size)
            
            # Get adaptive thresholds based on bbox size (distance from camera)
            adaptive_speed_multiplier = self._get_distance_based_multiplier(avg_bbox_size)
            adaptive_walking_speed = self._get_distance_based_walking_speed(avg_bbox_size)
            
            # Normalize speeds based on bbox size
            if self.use_size_normalization:
                normal_speed_normalized = normal_speed * size_norm_factor
                sudden_speed_normalized = sudden_speed * size_norm_factor
            else:
                normal_speed_normalized = normal_speed
                sudden_speed_normalized = sudden_speed
            
            # Determine speed unit
            if self.use_real_world_velocities:
                min_speed = self.min_detectable_speed_mps
                speed_unit = "m/s"
            else:
                min_speed = self.min_detectable_speed
                speed_unit = "px/s"
            
            # Detect sudden movement: adaptive speed change based on bbox size
            # Only trigger if normal speed is above minimum detectable threshold
            is_sudden = False
            confidence = 0.0
            description = ""
            
            if normal_speed_normalized > min_speed:
                # Compare sudden speed to normal speed
                speed_ratio = sudden_speed_normalized / normal_speed_normalized
                is_sudden = speed_ratio >= adaptive_speed_multiplier
                
                if is_sudden:
                    confidence = min(1.0, (speed_ratio - adaptive_speed_multiplier) / adaptive_speed_multiplier)
                    description = f"Person#{track_id} has accelerated suddenly ({speed_ratio:.2f}x speed increase from {normal_speed_normalized:.1f}{speed_unit} to {sudden_speed_normalized:.1f}{speed_unit})."
            elif sudden_speed_normalized > adaptive_walking_speed and normal_speed_normalized <= min_speed:
                # Object started moving from near-stationary into walking/running speed
                is_sudden = True
                confidence = min(1.0, sudden_speed_normalized / adaptive_walking_speed)
                description = f"Person#{track_id} has started moving suddenly ({sudden_speed_normalized:.1f}{speed_unit})."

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
                        'sudden_speed_normalized': sudden_speed_normalized,
                        'normal_speed_normalized': normal_speed_normalized,
                        'speed_ratio': sudden_speed_normalized / max(normal_speed_normalized, min_speed),
                        'avg_bbox_size': avg_bbox_size,
                        'size_norm_factor': size_norm_factor,
                        'adaptive_speed_multiplier': adaptive_speed_multiplier,
                        'adaptive_walking_speed': adaptive_walking_speed,
                        'speed_unit': speed_unit,
                        'use_real_world_velocities': self.use_real_world_velocities,
                        'use_size_normalization': self.use_size_normalization,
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
                
                # Draw circle around object with sudden movement
                circle_radius = 40
                cv2.circle(overlay, center, circle_radius, (0, 0, 255), 3)
                
                # Draw "SUDDEN MOVEMENT" label above the circle
                label_text = "SUDDEN MOVEMENT"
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
                
                # Draw velocity vectors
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
            tlbr = tracked_object["tlbr"]
            t, l, b, r = tlbr
            x = (l + r) / 2
            y = (t + b) / 2
            
            # Calculate bbox diagonal for size normalization
            bbox_diagonal = self._get_bbox_diagonal(tlbr)
            
            # Get depth estimate if available
            depth_est = None
            if self.use_real_world_velocities and self.depth_estimator:
                depth_est = self.get_depth_estimate(tracked_object)
            
            self.position_history[track_id].append((self.timer.frame, x, y, depth_est, bbox_diagonal))
    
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
            
            for frame, x, y, depth_est, _ in positions:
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
            start_frame, start_x, start_y, _, _ = positions[0]
            end_frame, end_x, end_y, _, _ = positions[-1]
            
            frame_diff = max(1, end_frame - start_frame)
            time_diff = self.timer.frames_to_seconds(frame_diff)
            dx = end_x - start_x
            dy = end_y - start_y

            vel_x = dx / time_diff if time_diff > 0 else 0
            vel_y = dy / time_diff if time_diff > 0 else 0
            
            return (vel_x, vel_y)