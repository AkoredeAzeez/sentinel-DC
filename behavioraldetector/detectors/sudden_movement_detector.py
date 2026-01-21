#sudden movement
from typing import Any, Dict, List, Tuple, Optional
from collections import defaultdict, deque

import cv2
from cv2.typing import MatLike
import numpy as np

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from .timer import Timer

Velocity = Tuple[float, float]

class SuddenMovementDetector(BaseDetector):
    """
    Detects sudden movements by analyzing acceleration of tracked objects.
    
    Core Concept:
    - Tracks position over time for each person
    - Calculates instantaneous velocity (speed + direction)
    - Detects when velocity changes rapidly (high acceleration)
    - Acceleration above threshold = sudden movement detected
    
    Key Innovation: Uses acceleration (change in velocity) rather than 
    absolute speed, so it works for both slow walkers and fast walkers.
    """
    def __init__(self, config: Dict[str, Any], timer: Timer):
        super().__init__(config, timer)
        self.cfg = config.get('sudden_movement', {})
        if not self.cfg:
            raise Warning("SuddenMovementDetector configuration missing 'sudden_movement' section.")

        # Acceleration-based detection parameters
        self.acceleration_threshold = self.cfg.get('acceleration_threshold', 30)  # px/s² for pixel mode
        self.acceleration_threshold_mps2 = self.cfg.get('acceleration_threshold_mps2', 3.0)  # m/s² for real-world mode
        
        # Window for calculating instantaneous velocity (smaller = more responsive)
        self.velocity_window_sec = self.cfg.get('velocity_window_sec', 0.2)  # 200ms windows
        
        # Minimum speed to avoid noise from stationary objects
        self.min_speed_threshold = self.cfg.get('min_speed_threshold', 10)  # px/s
        self.min_speed_threshold_mps = self.cfg.get('min_speed_threshold_mps', 0.2)  # m/s
        
        # Smoothing and noise reduction
        self.use_median_filtering = self.cfg.get('use_median_filtering', True)
        self.median_window_size = self.cfg.get('median_window_size', 5)
        
        # Cooldown to prevent repeated alerts for same event
        self.cooldown_sec = self.cfg.get('cooldown_sec', 2.0)
        
        # Minimum frames needed for reliable detection
        self.min_history_frames = self.cfg.get('min_history_frames', 5)
        
        # Distance-based threshold scaling
        self.scale_threshold_by_distance = self.cfg.get('scale_threshold_by_distance', False)
        self.near_distance_px = self.cfg.get('near_distance_px', 200)  # bbox diagonal
        self.far_distance_px = self.cfg.get('far_distance_px', 50)
        self.distance_scale_factor = self.cfg.get('distance_scale_factor', 2.0)  # Far objects need less acceleration
        
        # Use real-world velocities if depth is available
        self.use_real_world_velocities = self.cfg.get('use_real_world_velocities', self.depth_enabled)
        
        # History tracking - dynamically sized based on FPS
        self.history_duration_sec = self.cfg.get('history_duration_sec', 1.0)  # Keep 1 second of history
        max_position_history = max(30, self.timer.seconds_to_frames(self.history_duration_sec))
        max_velocity_history = max(15, max_position_history // 2)
        
        self.position_history = defaultdict(lambda: deque(maxlen=max_position_history))
        self.velocity_history = defaultdict(lambda: deque(maxlen=max_velocity_history))
        self.last_alert_time = defaultdict(float)  # Track last alert time per track_id
        
        self.min_history_frames = max(3, self.timer.seconds_to_frames(self.velocity_window_sec) + 1)

    def _get_bbox_diagonal(self, tlbr: Tuple[float, float, float, float]) -> float:
        """Calculate the diagonal of a bounding box to estimate object size."""
        t, l, b, r = tlbr
        width = r - l
        height = b - t
        diagonal = np.sqrt(width**2 + height**2)
        return max(diagonal, 1.0)

    def _get_distance_scale(self, bbox_diagonal: float) -> float:
        """
        Scale acceleration threshold based on distance from camera.
        Far objects (small bbox) need less acceleration to be considered "sudden".
        Near objects (large bbox) need more acceleration (to avoid jitter false positives).
        """
        if not self.scale_threshold_by_distance:
            return 1.0
        
        # Normalize bbox size to 0-1 range (0=far, 1=near)
        if bbox_diagonal <= self.far_distance_px:
            distance_norm = 0.0
        elif bbox_diagonal >= self.near_distance_px:
            distance_norm = 1.0
        else:
            distance_norm = (bbox_diagonal - self.far_distance_px) / (self.near_distance_px - self.far_distance_px)
        
        # Scale factor: far objects use lower threshold (1.0), near objects use higher (distance_scale_factor)
        scale = 1.0 + distance_norm * (self.distance_scale_factor - 1.0)
        return scale

    def _apply_median_filter(self, values: List[float], window_size: int = 5) -> float:
        """Apply median filter to reduce noise."""
        if len(values) < window_size:
            return np.median(values) if values else 0.0
        
        # Take last N values for median
        recent_values = list(values)[-window_size:]
        return np.median(recent_values)

    def _calculate_instantaneous_velocity(self, positions: deque, track_id: int) -> Optional[Velocity]:
        """
        Calculate velocity using recent position history.
        Uses small time window for instantaneous velocity.
        """
        if len(positions) < 2:
            return None
        
        # Get positions within velocity window
        window_frames = max(2, self.timer.seconds_to_frames(self.velocity_window_sec))
        recent_positions = list(positions)[-min(window_frames, len(positions)):]
        
        if len(recent_positions) < 2:
            return None
        
        if self.use_real_world_velocities and len(recent_positions[0]) > 3:
            # Real-world velocity calculation
            start_frame, start_x, start_y, start_depth, _ = recent_positions[0]
            end_frame, end_x, end_y, end_depth, _ = recent_positions[-1]
            
            # Check if we have depth and scale normalizer
            if start_depth and end_depth and self.scale_normalizer:
                wx1, wy1 = self.scale_normalizer.normalize_position((start_x, start_y), start_depth)
                wx2, wy2 = self.scale_normalizer.normalize_position((end_x, end_y), end_depth)
                
                time_diff = self.timer.frames_to_seconds(end_frame - start_frame)
                if time_diff <= 0:
                    return None
                
                vel_x = (wx2 - wx1) / time_diff
                vel_y = (wy2 - wy1) / time_diff
                return (vel_x, vel_y)
        
        # Pixel-based velocity calculation (fallback)
        start_frame, start_x, start_y, _, _ = recent_positions[0]
        end_frame, end_x, end_y, _, _ = recent_positions[-1]
        
        time_diff = self.timer.frames_to_seconds(end_frame - start_frame)
        if time_diff <= 0:
            return None
        
        vel_x = (end_x - start_x) / time_diff
        vel_y = (end_y - start_y) / time_diff
        
        return (vel_x, vel_y)

    def _calculate_acceleration(self, velocities: deque) -> Optional[float]:
        """
        Calculate acceleration magnitude from velocity history.
        Returns acceleration in appropriate units (px/s² or m/s²).
        """
        if len(velocities) < 2:
            return None
        
        # Get recent velocities
        recent_vels = list(velocities)[-min(5, len(velocities)):]
        if len(recent_vels) < 2:
            return None
        
        # Calculate frame-to-frame accelerations
        accelerations = []
        for i in range(1, len(recent_vels)):
            prev_vel_x, prev_vel_y = recent_vels[i-1]
            curr_vel_x, curr_vel_y = recent_vels[i]
            
            # Acceleration vector
            accel_x = curr_vel_x - prev_vel_x
            accel_y = curr_vel_y - prev_vel_y
            
            # Magnitude
            accel_mag = np.sqrt(accel_x**2 + accel_y**2)
            accelerations.append(accel_mag)
        
        if not accelerations:
            return None
        
        # Use median to reduce noise if enabled
        if self.use_median_filtering:
            return self._apply_median_filter(accelerations, min(self.median_window_size, len(accelerations)))
        else:
            return np.mean(accelerations)

    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        # Filter to only analyze humans (class 0)
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        # Update position and velocity histories
        self._update_histories(human_objects)
        
        events = []
        self.debug_overlay = None
        overlay_data = []
        
        current_time = self.timer.time()
        
        # DEBUG: Print diagnostic info every 30 frames
        if self.timer.frame % 30 == 0:
            print(f"\n=== Frame {self.timer.frame} ({current_time:.2f}s) ===")
            print(f"Tracking {len(human_objects)} people")
            for track_id in list(self.position_history.keys())[:3]:  # Show first 3
                pos_count = len(self.position_history[track_id])
                vel_count = len(self.velocity_history.get(track_id, []))
                print(f"  Person #{track_id}: {pos_count} positions, {vel_count} velocities")
        
        for track_id, positions in self.position_history.items():
            # Need minimum history for reliable detection
            if len(positions) < self.min_history_frames:
                continue
            
            # Check cooldown period
            if current_time - self.last_alert_time.get(track_id, 0) < self.cooldown_sec:
                continue
            
            # Calculate current velocity
            current_velocity = self._calculate_instantaneous_velocity(positions, track_id)
            if current_velocity is None:
                continue
            
            # Store velocity in history
            self.velocity_history[track_id].append(current_velocity)
            
            # Need at least 2 velocities to calculate acceleration
            if len(self.velocity_history[track_id]) < 2:
                continue
            
            # Calculate acceleration
            acceleration = self._calculate_acceleration(self.velocity_history[track_id])
            if acceleration is None:
                continue
            
            # Get current speed and position
            vel_x, vel_y = current_velocity
            current_speed = np.sqrt(vel_x**2 + vel_y**2)
            
            _, last_x, last_y, _, bbox_diagonal = positions[-1]
            
            # Determine thresholds based on mode
            if self.use_real_world_velocities:
                speed_threshold = self.min_speed_threshold_mps
                accel_threshold = self.acceleration_threshold_mps2
                speed_unit = "m/s"
                accel_unit = "m/s²"
            else:
                speed_threshold = self.min_speed_threshold
                accel_threshold = self.acceleration_threshold
                speed_unit = "px/s"
                accel_unit = "px/s²"
            
            # Scale threshold by distance if enabled
            distance_scale = self._get_distance_scale(bbox_diagonal)
            scaled_threshold = accel_threshold * distance_scale
            
            # DEBUG: Print detailed info for each person every 30 frames
            if self.timer.frame % 30 == 0:
                print(f"\n  Person #{track_id} Analysis:")
                print(f"    Speed: {current_speed:.1f} {speed_unit} (min: {speed_threshold:.1f})")
                print(f"    Acceleration: {acceleration:.1f} {accel_unit}")
                print(f"    Threshold: {scaled_threshold:.1f} {accel_unit} (base: {accel_threshold}, scale: {distance_scale:.2f})")
                print(f"    Bbox diagonal: {bbox_diagonal:.1f}px")
                print(f"    Would detect: {acceleration > scaled_threshold and current_speed >= speed_threshold}")
            
            # Ignore very low speeds (stationary/minimal movement)
            if current_speed < speed_threshold:
                if self.timer.frame % 30 == 0:
                    print(f"    ❌ SKIPPED: Speed too low ({current_speed:.1f} < {speed_threshold:.1f})")
                continue
            
            # Detect sudden movement: acceleration exceeds threshold
            is_sudden = acceleration > scaled_threshold
            
            if is_sudden:
                # Calculate confidence based on how much threshold was exceeded
                confidence = min(1.0, (acceleration - scaled_threshold) / scaled_threshold)
                
                description = (
                    f"Person#{track_id} sudden acceleration detected "
                    f"({acceleration:.1f}{accel_unit}, threshold: {scaled_threshold:.1f}{accel_unit}, "
                    f"speed: {current_speed:.1f}{speed_unit})."
                )
                
                # Print detection immediately
                print(f"\n🚨 SUDDEN MOVEMENT DETECTED at frame {self.timer.frame}!")
                print(f"   {description}")
                
                # Record alert time
                self.last_alert_time[track_id] = current_time
                
                overlay_data.append((last_x, last_y, acceleration, scaled_threshold))
                
                events.append(DetectionEvent(
                    event_type=EventType.SUDDEN_MOVEMENT.value,
                    confidence=confidence,
                    track_ids=[track_id],
                    description=description,
                    detected=True,
                    timestamp=current_time,
                    metadata={
                        'acceleration': acceleration,
                        'acceleration_threshold': scaled_threshold,
                        'base_threshold': accel_threshold,
                        'distance_scale': distance_scale,
                        'current_speed': current_speed,
                        'current_velocity': current_velocity,
                        'bbox_diagonal': bbox_diagonal,
                        'speed_unit': speed_unit,
                        'accel_unit': accel_unit,
                        'use_real_world_velocities': self.use_real_world_velocities,
                        'position_count': len(positions),
                        'velocity_count': len(self.velocity_history[track_id]),
                    }
                ))
            elif self.timer.frame % 30 == 0 and acceleration > 0:
                print(f"    ℹ️  Close but not detected: {acceleration:.1f} vs {scaled_threshold:.1f} {accel_unit}")
            
            if is_sudden:
                # Calculate confidence based on how much threshold was exceeded
                confidence = min(1.0, (acceleration - scaled_threshold) / scaled_threshold)
                
                description = (
                    f"Person#{track_id} sudden acceleration detected "
                    f"({acceleration:.1f}{accel_unit}, threshold: {scaled_threshold:.1f}{accel_unit}, "
                    f"speed: {current_speed:.1f}{speed_unit})."
                )
                
                # Record alert time
                self.last_alert_time[track_id] = current_time
                
                overlay_data.append((last_x, last_y, acceleration, scaled_threshold))
                
                events.append(DetectionEvent(
                    event_type=EventType.SUDDEN_MOVEMENT.value,
                    confidence=confidence,
                    track_ids=[track_id],
                    description=description,
                    detected=True,
                    timestamp=current_time,
                    metadata={
                        'acceleration': acceleration,
                        'acceleration_threshold': scaled_threshold,
                        'base_threshold': accel_threshold,
                        'distance_scale': distance_scale,
                        'current_speed': current_speed,
                        'current_velocity': current_velocity,
                        'bbox_diagonal': bbox_diagonal,
                        'speed_unit': speed_unit,
                        'accel_unit': accel_unit,
                        'use_real_world_velocities': self.use_real_world_velocities,
                        'position_count': len(positions),
                        'velocity_count': len(self.velocity_history[track_id]),
                    }
                ))
        
        # Create debug overlay function
        def debug_overlay(frame: MatLike) -> MatLike:
            overlay = frame.copy()
            
            for x, y, accel, threshold in overlay_data:
                center = (int(x), int(y))
                
                # Draw pulsing circle around object
                circle_radius = 50
                cv2.circle(overlay, center, circle_radius, (0, 0, 255), 4)
                cv2.circle(overlay, center, circle_radius - 10, (0, 0, 255), 2)
                
                # Draw "SUDDEN MOVEMENT" label
                label_text = "SUDDEN MOVEMENT"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                font_thickness = 2
                text_size = cv2.getTextSize(label_text, font, font_scale, font_thickness)[0]
                text_x = center[0] - text_size[0] // 2
                text_y = center[1] - circle_radius - 15
                
                # Background rectangle
                cv2.rectangle(overlay, 
                             (text_x - 5, text_y - text_size[1] - 5),
                             (text_x + text_size[0] + 5, text_y + 5),
                             (0, 0, 255), -1)
                cv2.putText(overlay, label_text, (text_x, text_y),
                           font, font_scale, (255, 255, 255), font_thickness)
                
                # Draw acceleration info
                accel_text = f"Accel: {accel:.1f}"
                accel_text_size = cv2.getTextSize(accel_text, font, 0.5, 1)[0]
                accel_x = center[0] - accel_text_size[0] // 2
                accel_y = center[1] + circle_radius + 25
                cv2.putText(overlay, accel_text, (accel_x, accel_y),
                           font, 0.5, (0, 0, 255), 2)
            
            alpha = 0.4
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            return frame
        
        self.debug_overlay = debug_overlay if overlay_data else None
            
        return events
    
    def _update_histories(self, tracked_objects: List[TrackedObject]):
        """Update position and velocity histories for all tracked objects."""
        current_frame = self.timer.frame
        
        # Track which IDs are still active
        active_ids = set()
        
        for tracked_object in tracked_objects:
            track_id = int(tracked_object['track_id'])
            active_ids.add(track_id)
            
            tlbr = tracked_object["tlbr"]
            t, l, b, r = tlbr
            x = (l + r) / 2
            y = (t + b) / 2
            
            # Calculate bbox diagonal
            bbox_diagonal = self._get_bbox_diagonal(tlbr)
            
            # Get depth estimate if available
            depth_est = None
            if self.use_real_world_velocities and self.depth_estimator:
                depth_est = self.get_depth_estimate(tracked_object)
            
            self.position_history[track_id].append((current_frame, x, y, depth_est, bbox_diagonal))
        
        # Clean up old tracks (not seen for a while)
        cleanup_threshold_frames = self.timer.seconds_to_frames(1.0)  # 1 second of inactivity
        inactive_ids = [tid for tid in self.position_history.keys() if tid not in active_ids]
        for tid in inactive_ids:
            # Only remove if haven't seen for multiple frames
            if tid in self.position_history and len(self.position_history[tid]) > 0:
                last_frame = self.position_history[tid][-1][0]
                if current_frame - last_frame > cleanup_threshold_frames:
                    del self.position_history[tid]
                    if tid in self.velocity_history:
                        del self.velocity_history[tid]
                    if tid in self.last_alert_time:
                        del self.last_alert_time[tid]