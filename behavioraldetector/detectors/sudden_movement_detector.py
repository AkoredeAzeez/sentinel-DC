"""
Sudden Movement Detection Module - Refactored for BaseDetector integration
Handles detection of sudden or unusual movement patterns
"""

import numpy as np
import time
from collections import defaultdict, deque
from typing import List, Dict, Optional, Tuple
from .base_detector import BaseDetector, DetectionEvent


class SuddenMovementDetector(BaseDetector):
    """Detects sudden or unusual movement patterns in tracked objects"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize SuddenMovementDetector
        
        Args:
            config: Full configuration dictionary
            fps: Frames per second for time and velocity calculations
        """
        super().__init__(config, fps)
        
        # Extract sudden movement specific config
        self.cfg = config.get('sudden_movement', {})
        
        # Movement parameters with enhanced defaults
        self.vel_threshold_px_per_sec = self.cfg.get('vel_threshold_px_per_sec', 150)
        self.acceleration_threshold = self.cfg.get('acceleration_threshold', 200)
        self.direction_change_threshold = self.cfg.get('direction_change_threshold', 120)  # degrees
        self.min_movement_distance = self.cfg.get('min_movement_distance', 20)  # pixels
        self.min_speed_for_direction = self.cfg.get('min_speed_for_direction', 30)  # px/s
        
        # Enhanced movement detection parameters
        self.sudden_acceleration_factor = self.cfg.get('sudden_acceleration_factor', 3.0)
        self.sudden_deceleration_factor = self.cfg.get('sudden_deceleration_factor', 0.3)
        self.erratic_direction_changes = self.cfg.get('erratic_direction_changes', 3)
        self.erratic_time_window = self.cfg.get('erratic_time_window', 5.0)  # seconds
        
        # Convert time-based parameters to frame-based
        self.erratic_window_frames = int(self.erratic_time_window * self.fps)
        
        # Tracking state
        self.last_positions = {}
        self.last_velocities = {}
        self.velocity_history = defaultdict(lambda: deque(maxlen=15))
        self.acceleration_history = defaultdict(lambda: deque(maxlen=10))
        self.direction_history = defaultdict(lambda: deque(maxlen=12))
        self.sudden_movement_flags = set()
        self.last_alert_times = defaultdict(float)
        
        # Movement pattern tracking
        self.movement_patterns = defaultdict(list)
        self.anomaly_scores = defaultdict(float)
        
        # Alert management
        self.alert_cooldown = self.cfg.get('alert_cooldown_sec', 2.0)  # seconds
        
        # Performance tracking
        self.detection_stats = {
            'total_detections': 0,
            'sudden_accelerations': 0,
            'sudden_decelerations': 0,
            'direction_changes': 0,
            'erratic_movements': 0,
            'stationary_to_moving': 0
        }
    
    def _extract_position_from_object(self, obj: Dict) -> Optional[Tuple[float, float]]:
        """
        Extract position from tracked object with comprehensive format support
        
        Args:
            obj: Tracked object dictionary
            
        Returns:
            Position tuple (x, y) or None if extraction fails
        """
        try:
            # Handle different position formats with priority
            if 'tlbr' in obj and len(obj['tlbr']) >= 4:
                # tlbr format: [top, left, bottom, right]
                t, l, b, r = obj['tlbr'][:4]
                center_x = (l + r) / 2
                center_y = (t + b) / 2
                return (float(center_x), float(center_y))
            
            elif 'bbox' in obj and len(obj['bbox']) >= 4:
                # bbox format: [x, y, w, h]
                x, y, w, h = obj['bbox'][:4]
                center_x = x + w / 2
                center_y = y + h / 2
                return (float(center_x), float(center_y))
            
            elif 'center' in obj and len(obj['center']) >= 2:
                x, y = obj['center'][:2]
                return (float(x), float(y))
            
            elif 'position' in obj and len(obj['position']) >= 2:
                x, y = obj['position'][:2]
                return (float(x), float(y))
            
            elif 'x' in obj and 'y' in obj:
                return (float(obj['x']), float(obj['y']))
                
        except (ValueError, TypeError, IndexError, KeyError):
            pass
        
        return None
    def calculate_velocity(self, track_id: int, current_pos: Tuple[float, float], 
                      timestamp: float) -> Tuple[float, float, float]:
        """
        Calculate velocity for a track using FRAME-BASED calculation
        
        Args:
            track_id: ID of the tracked object
            current_pos: Current (x, y) position
            timestamp: Current timestamp (used for tracking but not velocity calc)
            
        Returns:
            Tuple of (velocity_x, velocity_y, speed) in pixels per frame
        """
        if track_id not in self.last_positions:
            self.last_positions[track_id] = {
                'position': current_pos,
                'timestamp': timestamp,
                'frame_count': self.frame_count
            }
            return 0.0, 0.0, 0.0
        
        last_data = self.last_positions[track_id]
        
        # FRAME-BASED CALCULATION: Use frame difference instead of time difference
        frame_diff = max(1, self.frame_count - last_data['frame_count'])
        
        # Calculate velocity components (pixels per frame)
        dx = current_pos[0] - last_data['position'][0]
        dy = current_pos[1] - last_data['position'][1]
        
        vel_x = dx / frame_diff  # pixels per frame
        vel_y = dy / frame_diff  # pixels per frame
        speed = np.sqrt(vel_x**2 + vel_y**2)  # pixels per frame
        
        # Update tracking data
        self.last_positions[track_id] = {
            'position': current_pos,
            'timestamp': timestamp,
            'frame_count': self.frame_count
        }
        
        self.last_velocities[track_id] = {
            'velocity': (vel_x, vel_y),
            'speed': speed,
            'timestamp': timestamp,
            'frame_count': self.frame_count
        }
        
        return vel_x, vel_y, speed
   
    def calculate_acceleration(self, track_id: int, current_velocity: Tuple[float, float], 
                             timestamp: float) -> float:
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
        dt = max(1.0 / self.fps, timestamp - prev_timestamp)
        
        # Calculate acceleration
        acc_x = (current_velocity[0] - prev_velocity[0]) / dt
        acc_y = (current_velocity[1] - prev_velocity[1]) / dt
        acceleration = np.sqrt(acc_x**2 + acc_y**2)
        
        # Update history
        vel_history.append((current_velocity, timestamp))
        self.acceleration_history[track_id].append((acceleration, timestamp))
        
        return acceleration
    
    def calculate_direction_change(self, track_id: int, current_velocity: Tuple[float, float], 
                                 current_speed: float) -> float:
        """
        Calculate direction change in degrees
        
        Args:
            track_id: ID of the tracked object
            current_velocity: Current velocity as (vel_x, vel_y)
            current_speed: Current speed magnitude
            
        Returns:
            Direction change in degrees
        """
        vel_history = self.velocity_history[track_id]
        
        if len(vel_history) < 1 or current_speed < self.min_speed_for_direction:
            return 0.0
        
        # Get previous velocity
        prev_velocity, _ = vel_history[-1]
        prev_speed = np.sqrt(prev_velocity[0]**2 + prev_velocity[1]**2)
        
        if prev_speed < self.min_speed_for_direction:
            return 0.0
        
        # Calculate angles (only if both velocities are significant)
        current_angle = np.arctan2(current_velocity[1], current_velocity[0])
        prev_angle = np.arctan2(prev_velocity[1], prev_velocity[0])
        
        # Calculate angle difference
        angle_diff = np.abs(current_angle - prev_angle)
        angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Take smaller angle
        
        # Convert to degrees
        direction_change = np.degrees(angle_diff)
        
        # Update direction history
        self.direction_history[track_id].append((direction_change, time.time()))
        
        return direction_change
    
    def detect_speed_anomaly(self, track_id: int, speed: float, timestamp: float) -> Optional[DetectionEvent]:
        """
        Detect sudden speed changes
        
        Args:
            track_id: ID of the tracked object
            speed: Current speed
            timestamp: Current timestamp
            
        Returns:
            Detection result if anomaly detected, None otherwise
        """
        if track_id not in self.last_velocities:
            return None
        
        last_speed = self.last_velocities[track_id]['speed']
        
        # Check for sudden acceleration
        if (speed > self.vel_threshold_px_per_sec and 
            last_speed > 0 and 
            speed >= last_speed * self.sudden_acceleration_factor):
            
            confidence = min(0.9, (speed / self.vel_threshold_px_per_sec) * 0.7)
            self.detection_stats['sudden_accelerations'] += 1
            
            return DetectionEvent(
                event_type="sudden_acceleration",
                confidence=confidence,
                track_ids=[track_id],
                description=f"Sudden acceleration: {last_speed:.1f} → {speed:.1f} px/s",
                detected=True,
                timestamp=timestamp,
                metadata={
                    'current_speed': speed,
                    'previous_speed': last_speed,
                    'speed_ratio': speed / max(last_speed, 1e-6),
                    'acceleration_factor': self.sudden_acceleration_factor,
                    'detector_name': 'SuddenMovementDetector',
                    'frame_count': self.frame_count
                }
            )
        
        # Check for sudden deceleration
        elif (last_speed > self.vel_threshold_px_per_sec and 
              speed >= 0 and 
              speed <= last_speed * self.sudden_deceleration_factor):
            
            confidence = min(0.85, (last_speed / self.vel_threshold_px_per_sec) * 0.6)
            self.detection_stats['sudden_decelerations'] += 1
            
            return DetectionEvent(
                event_type="sudden_deceleration",
                confidence=confidence,
                track_ids=[track_id],
                description=f"Sudden deceleration: {last_speed:.1f} → {speed:.1f} px/s",
                detected=True,
                timestamp=timestamp,
                metadata={
                    'current_speed': speed,
                    'previous_speed': last_speed,
                    'speed_ratio': speed / max(last_speed, 1e-6),
                    'deceleration_factor': self.sudden_deceleration_factor,
                    'detector_name': 'SuddenMovementDetector',
                    'frame_count': self.frame_count
                }
            )
        
        return None
    
    def detect_direction_anomaly(self, track_id: int, direction_change: float, 
                               current_speed: float, timestamp: float) -> Optional[DetectionEvent]:
        """
        Detect sudden direction changes
        
        Args:
            track_id: ID of the tracked object
            direction_change: Direction change in degrees
            current_speed: Current speed
            timestamp: Current timestamp
            
        Returns:
            Detection result if anomaly detected, None otherwise
        """
        if direction_change > self.direction_change_threshold and current_speed > self.min_speed_for_direction:
            # Higher confidence for direction changes at higher speeds
            speed_factor = min(1.0, current_speed / self.vel_threshold_px_per_sec)
            direction_factor = min(1.0, direction_change / 180.0)
            
            confidence = 0.4 + direction_factor * 0.3 + speed_factor * 0.25
            confidence = min(0.9, confidence)
            
            self.detection_stats['direction_changes'] += 1
            
            return DetectionEvent(
                event_type="sudden_direction_change",
                confidence=confidence,
                track_ids=[track_id],
                description=f"Sharp turn: {direction_change:.1f}° at {current_speed:.1f} px/s",
                detected=True,
                timestamp=timestamp,
                metadata={
                    'direction_change': direction_change,
                    'current_speed': current_speed,
                    'speed_factor': speed_factor,
                    'direction_factor': direction_factor,
                    'detector_name': 'SuddenMovementDetector',
                    'frame_count': self.frame_count
                }
            )
        
        return None
    
    def detect_erratic_movement(self, track_id: int, timestamp: float) -> Optional[DetectionEvent]:
        """
        Detect erratic movement patterns based on multiple direction changes
        
        Args:
            track_id: ID of the tracked object
            timestamp: Current timestamp
            
        Returns:
            Detection result if erratic movement detected, None otherwise
        """
        direction_history = self.direction_history[track_id]
        
        if len(direction_history) < self.erratic_direction_changes:
            return None
        
        # Check recent direction changes within time window
        cutoff_time = timestamp - self.erratic_time_window
        recent_changes = [
            change for change, t in direction_history 
            if t >= cutoff_time and change > self.direction_change_threshold * 0.7
        ]
        
        if len(recent_changes) >= self.erratic_direction_changes:
            # Calculate erratic score based on frequency and magnitude
            avg_change = np.mean(recent_changes)
            change_frequency = len(recent_changes) / self.erratic_time_window
            
            erratic_score = min(1.0, (avg_change / 180.0) * 0.5 + (change_frequency / 2.0) * 0.5)
            confidence = 0.5 + erratic_score * 0.4
            confidence = min(0.9, confidence)
            
            self.detection_stats['erratic_movements'] += 1
            
            return DetectionEvent(
                event_type="erratic_movement",
                confidence=confidence,
                track_ids=[track_id],
                description=f"Erratic movement: {len(recent_changes)} direction changes in {self.erratic_time_window:.1f}s",
                detected=True,
                timestamp=timestamp,
                metadata={
                    'direction_changes_count': len(recent_changes),
                    'average_change': avg_change,
                    'change_frequency': change_frequency,
                    'erratic_score': erratic_score,
                    'time_window': self.erratic_time_window,
                    'detector_name': 'SuddenMovementDetector',
                    'frame_count': self.frame_count
                }
            )
        
        return None
    
    def detect_stationary_to_moving(self, track_id: int, speed: float, 
                                  timestamp: float) -> Optional[DetectionEvent]:
        """
        Detect sudden movement from stationary state
        
        Args:
            track_id: ID of the tracked object
            speed: Current speed
            timestamp: Current timestamp
            
        Returns:
            Detection result if transition detected, None otherwise
        """
        if track_id not in self.last_velocities:
            return None
        
        last_speed = self.last_velocities[track_id]['speed']
        stationary_threshold = 15.0  # px/s
        
        # Check for transition from stationary to moving
        if (last_speed <= stationary_threshold and  # Was stationary
            speed > self.vel_threshold_px_per_sec * 0.5):  # Now moving significantly
            
            confidence = min(0.8, speed / self.vel_threshold_px_per_sec)
            self.detection_stats['stationary_to_moving'] += 1
            
            return DetectionEvent(
                event_type="stationary_to_moving",
                confidence=confidence,
                track_ids=[track_id],
                description=f"Sudden start: {last_speed:.1f} → {speed:.1f} px/s",
                detected=True,
                timestamp=timestamp,
                metadata={
                    'final_speed': speed,
                    'initial_speed': last_speed,
                    'speed_increase': speed - last_speed,
                    'stationary_threshold': stationary_threshold,
                    'detector_name': 'SuddenMovementDetector',
                    'frame_count': self.frame_count
                }
            )
        
        return None
    
    def should_alert(self, track_id: int, event_type: str, timestamp: float) -> bool:
        """
        Check if we should generate an alert based on cooldown
        
        Args:
            track_id: Track ID
            event_type: Type of event
            timestamp: Current timestamp
            
        Returns:
            True if alert should be generated
        """
        alert_key = f"{track_id}_{event_type}"
        
        if alert_key in self.last_alert_times:
            time_since_last = timestamp - self.last_alert_times[alert_key]
            if time_since_last < self.alert_cooldown:
                return False
        
        self.last_alert_times[alert_key] = timestamp
        return True
    
    def update_anomaly_score(self, track_id: int, detection_type: str, confidence: float):
        """Update anomaly score for a track"""
        if detection_type in ["sudden_acceleration", "sudden_direction_change", "erratic_movement"]:
            self.anomaly_scores[track_id] = min(1.0, self.anomaly_scores[track_id] + confidence * 0.2)
        
        # Decay anomaly scores over time
        self.anomaly_scores[track_id] *= 0.98
    
    def cleanup_old_data(self, active_track_ids: set, current_timestamp: float):
        """
        Clean up old tracking data for inactive tracks
        
        Args:
            active_track_ids: Set of currently active track IDs
            current_timestamp: Current timestamp
        """
        # Clean up data for inactive tracks
        all_tracked_ids = set(self.last_positions.keys())
        inactive_ids = all_tracked_ids - active_track_ids
        
        cleanup_threshold = 30.0  # seconds
        
        for tid in list(all_tracked_ids):
            # Check if track should be cleaned up
            should_cleanup = False
            
            if tid in inactive_ids:
                should_cleanup = True
            elif tid in self.last_positions:
                last_seen = self.last_positions[tid]['timestamp']
                if current_timestamp - last_seen > cleanup_threshold:
                    should_cleanup = True
            
            if should_cleanup:
                # Clean up all data for this track
                self.last_positions.pop(tid, None)
                self.last_velocities.pop(tid, None)
                self.velocity_history.pop(tid, None)
                self.acceleration_history.pop(tid, None)
                self.direction_history.pop(tid, None)
                self.movement_patterns.pop(tid, None)
                self.anomaly_scores.pop(tid, None)
                self.sudden_movement_flags.discard(tid)
                
                # Clean up alert times for this track
                alert_keys_to_remove = [key for key in self.last_alert_times.keys() 
                                      if key.startswith(f"{tid}_")]
                for key in alert_keys_to_remove:
                    del self.last_alert_times[key]
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Main detection method for sudden movement behaviors
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of DetectionEvent objects
        """
        try:
            self.update_frame_count()
            
            # Validate input
            if not isinstance(tracked_objects, list):
                return []
            
            detections = []
            current_timestamp = time.time()
            active_track_ids = set()
            
            # Process each tracked object
            for obj in tracked_objects:
                if not isinstance(obj, dict) or 'track_id' not in obj:
                    continue
                
                try:
                    track_id = int(obj['track_id'])
                    active_track_ids.add(track_id)
                except (ValueError, TypeError):
                    continue
                
                # Extract position
                current_pos = self._extract_position_from_object(obj)
                if current_pos is None:
                    continue
                
                # Calculate movement metrics
                vel_x, vel_y, speed = self.calculate_velocity(track_id, current_pos, current_timestamp)
                
                # Skip if movement is too small to be significant
                if speed < self.min_movement_distance / self.fps:
                    continue
                
                # Calculate additional metrics
                acceleration = self.calculate_acceleration(track_id, (vel_x, vel_y), current_timestamp)
                direction_change = self.calculate_direction_change(track_id, (vel_x, vel_y), speed)
                
                # Run various detection methods
                detection_methods = [
                    ('speed', self.detect_speed_anomaly(track_id, speed, current_timestamp)),
                    ('direction', self.detect_direction_anomaly(track_id, direction_change, speed, current_timestamp)),
                    ('erratic', self.detect_erratic_movement(track_id, current_timestamp)),
                    ('stationary', self.detect_stationary_to_moving(track_id, speed, current_timestamp))
                ]
                
                # Collect valid detections with cooldown check
                for method_name, detection in detection_methods:
                    if (detection and detection.detected and 
                        self.should_alert(track_id, detection.event_type, current_timestamp)):
                        
                        # Update anomaly score and add to metadata
                        self.update_anomaly_score(track_id, detection.event_type, detection.confidence)
                        
                        if detection.metadata:
                            detection.metadata['anomaly_score'] = self.anomaly_scores.get(track_id, 0.0)
                        
                        detections.append(detection)
                        self.detection_stats['total_detections'] += 1
            
            # Clean up old data
            self.cleanup_old_data(active_track_ids, current_timestamp)
            
            return detections
            
        except Exception as e:
            # Return empty list on any major error to prevent system crash
            return []
    
    def get_status(self) -> Dict:
        """Get current sudden movement detector status"""
        return {
            'detector_name': 'SuddenMovementDetector',
            'tracked_objects': len(self.last_positions),
            'objects_with_anomalies': len([tid for tid, score in self.anomaly_scores.items() if score > 0.3]),
            'total_velocity_history': sum(len(h) for h in self.velocity_history.values()),
            'total_acceleration_history': sum(len(h) for h in self.acceleration_history.values()),
            'total_direction_history': sum(len(h) for h in self.direction_history.values()),
            'average_anomaly_score': np.mean(list(self.anomaly_scores.values())) if self.anomaly_scores else 0.0,
            'detection_stats': self.detection_stats.copy(),
            'parameters': {
                'velocity_threshold': self.vel_threshold_px_per_sec,
                'acceleration_threshold': self.acceleration_threshold,
                'direction_change_threshold': self.direction_change_threshold,
                'min_movement_distance': self.min_movement_distance,
                'sudden_acceleration_factor': self.sudden_acceleration_factor,
                'sudden_deceleration_factor': self.sudden_deceleration_factor,
                'erratic_direction_changes': self.erratic_direction_changes,
                'erratic_time_window': self.erratic_time_window,
                'alert_cooldown': self.alert_cooldown
            },
            'frame_count': self.frame_count,
            'memory_usage': {
                'position_histories': len(self.last_positions),
                'velocity_histories': len(self.velocity_history),
                'acceleration_histories': len(self.acceleration_history),
                'direction_histories': len(self.direction_history),
                'alert_timers': len(self.last_alert_times)
            }
        }
    
    def reset(self):
        """Reset all sudden movement detection state"""
        super().reset()
        self.last_positions.clear()
        self.last_velocities.clear()
        self.velocity_history.clear()
        self.acceleration_history.clear()
        self.direction_history.clear()
        self.sudden_movement_flags.clear()
        self.movement_patterns.clear()
        self.anomaly_scores.clear()
        self.last_alert_times.clear()
        
        # Reset detection stats
        self.detection_stats = {
            'total_detections': 0,
            'sudden_accelerations': 0,
            'sudden_decelerations': 0,
            'direction_changes': 0,
            'erratic_movements': 0,
            'stationary_to_moving': 0
        }
    
    def get_debug_info(self, track_id: int) -> Dict:
        """
        Get detailed debug information for a specific track ID
        
        Args:
            track_id: Track ID to get debug info for
            
        Returns:
            Dictionary with debug information
        """
        if track_id not in self.last_positions:
            return {'error': f'Track ID {track_id} not found'}
        
        debug_info = {
            'track_id': track_id,
            'last_position': self.last_positions.get(track_id),
            'last_velocity': self.last_velocities.get(track_id),
            'velocity_history_length': len(self.velocity_history.get(track_id, [])),
            'acceleration_history_length': len(self.acceleration_history.get(track_id, [])),
            'direction_history_length': len(self.direction_history.get(track_id, [])),
            'anomaly_score': self.anomaly_scores.get(track_id, 0.0),
            'is_flagged': track_id in self.sudden_movement_flags
        }
        
        # Add recent history samples
        if track_id in self.velocity_history:
            recent_velocities = list(self.velocity_history[track_id])[-3:]
            debug_info['recent_velocities'] = recent_velocities
        
        if track_id in self.acceleration_history:
            recent_accelerations = list(self.acceleration_history[track_id])[-3:]
            debug_info['recent_accelerations'] = recent_accelerations
        
        if track_id in self.direction_history:
            recent_directions = list(self.direction_history[track_id])[-3:]
            debug_info['recent_direction_changes'] = recent_directions
        
        return debug_info