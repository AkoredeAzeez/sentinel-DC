"""
Sudden Movement Detection Module
Handles detection of sudden or unusual movement patterns
"""

import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from utils import now_ts

@dataclass
class SuddenMovementDetection:
    """Detection result for sudden movement behaviors"""
    detected: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str
    metadata: Optional[Dict] = None

class SuddenMovementDetector:
    """Detects sudden or unusual movement patterns in tracked objects"""
    
    def __init__(self, cfg, fps):
        """
        Initialize SuddenMovementDetector
        
        Args:
            cfg: Configuration dictionary with sudden_movement parameters
            fps: Frames per second for time and velocity calculations
        """
        self.cfg = cfg.get('sudden_movement', {})
        self.fps = fps
        
        # Movement parameters
        self.vel_threshold_px_per_sec = self.cfg.get('vel_threshold_px_per_sec', 200)
        self.acceleration_threshold = self.cfg.get('acceleration_threshold', 150)
        self.direction_change_threshold = self.cfg.get('direction_change_threshold', 90)  # degrees
        self.erratic_movement_window = self.cfg.get('erratic_movement_window', 2.0)  # seconds
        self.min_movement_distance = self.cfg.get('min_movement_distance', 10)  # pixels
        
        # Convert time-based parameters to frame-based
        self.erratic_window_frames = int(self.erratic_movement_window * self.fps)
        
        # Tracking state
        self.last_velocity = {}
        self.velocity_history = defaultdict(lambda: deque(maxlen=10))
        self.acceleration_history = defaultdict(lambda: deque(maxlen=5))
        self.direction_history = defaultdict(lambda: deque(maxlen=8))
        self.sudden_movement_flags = set()
        
        # Movement pattern tracking
        self.movement_patterns = defaultdict(list)
        self.anomaly_scores = defaultdict(float)
    
    def calculate_velocity(self, track_id, current_pos, timestamp) -> Tuple[float, float, float]:
        """
        Calculate velocity for a track
        
        Args:
            track_id: ID of the tracked object
            current_pos: Current (x, y) position
            timestamp: Current timestamp
            
        Returns:
            Tuple of (velocity_x, velocity_y, speed)
        """
        if track_id not in self.last_velocity:
            self.last_velocity[track_id] = {
                'position': current_pos,
                'timestamp': timestamp,
                'velocity': (0.0, 0.0),
                'speed': 0.0
            }
            return 0.0, 0.0, 0.0
        
        last_data = self.last_velocity[track_id]
        dt = max(1e-6, timestamp - last_data['timestamp'])
        
        # Calculate velocity components
        vel_x = (current_pos[0] - last_data['position'][0]) / dt
        vel_y = (current_pos[1] - last_data['position'][1]) / dt
        speed = np.sqrt(vel_x**2 + vel_y**2)
        
        # Update tracking data
        self.last_velocity[track_id] = {
            'position': current_pos,
            'timestamp': timestamp,
            'velocity': (vel_x, vel_y),
            'speed': speed
        }
        
        return vel_x, vel_y, speed
    
    def calculate_acceleration(self, track_id, current_velocity, timestamp) -> float:
        """
        Calculate acceleration for a track
        
        Args:
            track_id: ID of the tracked object
            current_velocity: Current velocity as (vel_x, vel_y)
            timestamp: Current timestamp
            
        Returns:
            Acceleration magnitude
        """
        vel_history = self.velocity_history[track_id]
        
        if len(vel_history) < 1:
            vel_history.append((current_velocity, timestamp))
            return 0.0
        
        # Get previous velocity
        prev_velocity, prev_timestamp = vel_history[-1]
        dt = max(1e-6, timestamp - prev_timestamp)
        
        # Calculate acceleration
        acc_x = (current_velocity[0] - prev_velocity[0]) / dt
        acc_y = (current_velocity[1] - prev_velocity[1]) / dt
        acceleration = np.sqrt(acc_x**2 + acc_y**2)
        
        # Update history
        vel_history.append((current_velocity, timestamp))
        self.acceleration_history[track_id].append(acceleration)
        
        return acceleration
    
    def calculate_direction_change(self, track_id, current_velocity) -> float:
        """
        Calculate direction change in degrees
        
        Args:
            track_id: ID of the tracked object
            current_velocity: Current velocity as (vel_x, vel_y)
            
        Returns:
            Direction change in degrees
        """
        vel_history = self.velocity_history[track_id]
        
        if len(vel_history) < 2:
            return 0.0
        
        # Get previous velocity
        prev_velocity, _ = vel_history[-2]
        
        # Calculate angles
        current_angle = np.arctan2(current_velocity[1], current_velocity[0])
        prev_angle = np.arctan2(prev_velocity[1], prev_velocity[0])
        
        # Calculate angle difference
        angle_diff = np.abs(current_angle - prev_angle)
        angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Take smaller angle
        
        # Convert to degrees
        direction_change = np.degrees(angle_diff)
        
        # Update direction history
        self.direction_history[track_id].append(direction_change)
        
        return direction_change
    
    def detect_speed_anomaly(self, track_id, speed, timestamp) -> Optional[SuddenMovementDetection]:
        """
        Detect sudden speed changes
        
        Args:
            track_id: ID of the tracked object
            speed: Current speed
            timestamp: Current timestamp
            
        Returns:
            Detection result if anomaly detected, None otherwise
        """
        if track_id not in self.last_velocity:
            return None
        
        last_speed = self.last_velocity[track_id]['speed']
        
        # Check for sudden acceleration
        if speed > self.vel_threshold_px_per_sec and last_speed < speed * 0.6:
            confidence = min(0.9, speed / self.vel_threshold_px_per_sec)
            
            return SuddenMovementDetection(
                detected=True,
                confidence=confidence,
                event_type="sudden_acceleration",
                track_ids=[track_id],
                description=f"Sudden acceleration detected: {speed:.1f} px/s (from {last_speed:.1f} px/s)",
                metadata={
                    'current_speed': speed,
                    'previous_speed': last_speed,
                    'speed_ratio': speed / max(last_speed, 1e-6),
                    'timestamp': timestamp
                }
            )
        
        # Check for sudden deceleration
        elif last_speed > self.vel_threshold_px_per_sec and speed < last_speed * 0.4:
            confidence = min(0.8, last_speed / self.vel_threshold_px_per_sec)
            
            return SuddenMovementDetection(
                detected=True,
                confidence=confidence,
                event_type="sudden_deceleration",
                track_ids=[track_id],
                description=f"Sudden deceleration detected: {speed:.1f} px/s (from {last_speed:.1f} px/s)",
                metadata={
                    'current_speed': speed,
                    'previous_speed': last_speed,
                    'speed_ratio': speed / max(last_speed, 1e-6),
                    'timestamp': timestamp
                }
            )
        
        return None
    
    def detect_direction_anomaly(self, track_id, direction_change) -> Optional[SuddenMovementDetection]:
        """
        Detect sudden direction changes
        
        Args:
            track_id: ID of the tracked object
            direction_change: Direction change in degrees
            
        Returns:
            Detection result if anomaly detected, None otherwise
        """
        if direction_change > self.direction_change_threshold:
            # Get current speed for context
            current_speed = self.last_velocity.get(track_id, {}).get('speed', 0.0)
            
            # Higher confidence for direction changes at higher speeds
            speed_factor = min(1.0, current_speed / 100.0)
            confidence = 0.5 + (direction_change / 180.0) * 0.3 + speed_factor * 0.2
            confidence = min(0.9, confidence)
            
            return SuddenMovementDetection(
                detected=True,
                confidence=confidence,
                event_type="sudden_direction_change",
                track_ids=[track_id],
                description=f"Sudden direction change: {direction_change:.1f}° at {current_speed:.1f} px/s",
                metadata={
                    'direction_change': direction_change,
                    'current_speed': current_speed,
                    'speed_factor': speed_factor
                }
            )
        
        return None
    
    def detect_erratic_movement(self, track_id, timestamp) -> Optional[SuddenMovementDetection]:
        """
        Detect erratic movement patterns
        
        Args:
            track_id: ID of the tracked object
            timestamp: Current timestamp
            
        Returns:
            Detection result if erratic movement detected, None otherwise
        """
        direction_history = self.direction_history[track_id]
        acceleration_history = self.acceleration_history[track_id]
        
        if len(direction_history) < 4 or len(acceleration_history) < 3:
            return None
        
        # Check for multiple direction changes
        recent_direction_changes = list(direction_history)[-4:]
        significant_changes = sum(1 for change in recent_direction_changes 
                                if change > self.direction_change_threshold * 0.6)
        
        # Check for variable acceleration
        recent_accelerations = list(acceleration_history)[-3:]
        avg_acceleration = np.mean(recent_accelerations)
        acceleration_variance = np.var(recent_accelerations)
        
        # Erratic movement criteria
        erratic_score = 0.0
        
        # Multiple direction changes
        if significant_changes >= 3:
            erratic_score += 0.4
        
        # High acceleration variance
        if acceleration_variance > self.acceleration_threshold * 0.5:
            erratic_score += 0.3
        
        # Frequent speed changes
        if track_id in self.velocity_history:
            recent_speeds = [np.sqrt(vel[0][0]**2 + vel[0][1]**2) 
                           for vel in list(self.velocity_history[track_id])[-5:]]
            if len(recent_speeds) >= 3:
                speed_variance = np.var(recent_speeds)
                if speed_variance > 5000:  # High speed variance threshold
                    erratic_score += 0.3
        
        if erratic_score >= 0.6:
            return SuddenMovementDetection(
                detected=True,
                confidence=min(0.85, erratic_score),
                event_type="erratic_movement",
                track_ids=[track_id],
                description=f"Erratic movement pattern detected (score: {erratic_score:.2f})",
                metadata={
                    'erratic_score': erratic_score,
                    'direction_changes': significant_changes,
                    'acceleration_variance': acceleration_variance,
                    'timestamp': timestamp
                }
            )
        
        return None
    
    def detect_stationary_to_moving(self, track_id, speed, timestamp) -> Optional[SuddenMovementDetection]:
        """
        Detect sudden movement from stationary state
        
        Args:
            track_id: ID of the tracked object
            speed: Current speed
            timestamp: Current timestamp
            
        Returns:
            Detection result if transition detected, None otherwise
        """
        if track_id not in self.last_velocity:
            return None
        
        last_speed = self.last_velocity[track_id]['speed']
        
        # Check for transition from stationary to moving
        if (last_speed < 20.0 and  # Was nearly stationary
            speed > self.vel_threshold_px_per_sec * 0.6):  # Now moving significantly
            
            confidence = min(0.8, speed / self.vel_threshold_px_per_sec)
            
            return SuddenMovementDetection(
                detected=True,
                confidence=confidence,
                event_type="stationary_to_moving",
                track_ids=[track_id],
                description=f"Sudden movement from stationary: 0 → {speed:.1f} px/s",
                metadata={
                    'final_speed': speed,
                    'initial_speed': last_speed,
                    'timestamp': timestamp
                }
            )
        
        return None
    
    def update_anomaly_score(self, track_id, detection_type, confidence):
        """Update anomaly score for a track"""
        if detection_type in ["sudden_acceleration", "sudden_direction_change", "erratic_movement"]:
            self.anomaly_scores[track_id] = min(1.0, self.anomaly_scores[track_id] + confidence * 0.3)
        
        # Decay anomaly scores over time
        self.anomaly_scores[track_id] *= 0.95
    
    def cleanup_old_data(self, active_track_ids, current_timestamp):
        """
        Clean up old tracking data for inactive tracks
        
        Args:
            active_track_ids: Set of currently active track IDs
            current_timestamp: Current timestamp
        """
        # Remove data for inactive tracks
        all_tracked_ids = set(self.last_velocity.keys())
        inactive_ids = all_tracked_ids - active_track_ids
        
        for tid in inactive_ids:
            # Check if track has been inactive for too long
            if tid in self.last_velocity:
                last_seen = self.last_velocity[tid]['timestamp']
                if current_timestamp - last_seen > 30.0:  # 30 second threshold
                    # Clean up all data for this track
                    self.last_velocity.pop(tid, None)
                    self.velocity_history.pop(tid, None)
                    self.acceleration_history.pop(tid, None)
                    self.direction_history.pop(tid, None)
                    self.movement_patterns.pop(tid, None)
                    self.anomaly_scores.pop(tid, None)
                    self.sudden_movement_flags.discard(tid)
    
    def detect(self, positions) -> List[SuddenMovementDetection]:
        """
        Main detection method for sudden movement behaviors
        
        Args:
            positions: Dictionary of {track_id: deque of (x, y, timestamp) tuples}
            
        Returns:
            List of SuddenMovementDetection objects
        """
        detections = []
        current_timestamp = now_ts()
        active_track_ids = set()
        
        # Process each tracked object
        for track_id, position_history in positions.items():
            if not position_history:
                continue
            
            active_track_ids.add(track_id)
            
            # Get current position and timestamp
            x, y, timestamp = position_history[-1]
            current_pos = (x, y)
            
            # Calculate movement metrics
            vel_x, vel_y, speed = self.calculate_velocity(track_id, current_pos, timestamp)
            
            # Skip if movement is too small to be significant
            if speed < self.min_movement_distance:
                continue
            
            acceleration = self.calculate_acceleration(track_id, (vel_x, vel_y), timestamp)
            direction_change = self.calculate_direction_change(track_id, (vel_x, vel_y))
            
            # Run various detection methods
            detection_methods = [
                self.detect_speed_anomaly(track_id, speed, timestamp),
                self.detect_direction_anomaly(track_id, direction_change),
                self.detect_erratic_movement(track_id, timestamp),
                self.detect_stationary_to_moving(track_id, speed, timestamp)
            ]
            
            # Collect valid detections
            for detection in detection_methods:
                if detection and detection.detected:
                    detections.append(detection)
                    self.update_anomaly_score(track_id, detection.event_type, detection.confidence)
                    
                    # Add anomaly score to metadata
                    if detection.metadata:
                        detection.metadata['anomaly_score'] = self.anomaly_scores[track_id]
        
        # Clean up old data
        self.cleanup_old_data(active_track_ids, current_timestamp)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current sudden movement detector status"""
        return {
            'tracked_objects': len(self.last_velocity),
            'objects_with_anomalies': len([tid for tid, score in self.anomaly_scores.items() if score > 0.3]),
            'total_velocity_history': sum(len(h) for h in self.velocity_history.values()),
            'total_acceleration_history': sum(len(h) for h in self.acceleration_history.values()),
            'average_anomaly_score': np.mean(list(self.anomaly_scores.values())) if self.anomaly_scores else 0.0,
            'parameters': {
                'velocity_threshold': self.vel_threshold_px_per_sec,
                'acceleration_threshold': self.acceleration_threshold,
                'direction_change_threshold': self.direction_change_threshold,
                'min_movement_distance': self.min_movement_distance
            }
        }
    
    def reset(self):
        """Reset all sudden movement detection state"""
        self.last_velocity.clear()
        self.velocity_history.clear()
        self.acceleration_history.clear()
        self.direction_history.clear()
        self.sudden_movement_flags.clear()
        self.movement_patterns.clear()
        self.anomaly_scores.clear()