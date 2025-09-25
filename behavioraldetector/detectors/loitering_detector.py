"""
Loitering Detection Module - Refactored to use BaseDetector interface
Handles detection of people staying in one area for extended periods
"""

import numpy as np
import time
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional
from .base_detector import BaseDetector, DetectionEvent


class LoiteringDetector(BaseDetector):
    """Detects when people stay in one area for too long (loitering behavior)"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize LoiteringDetector
        
        Args:
            config: Full configuration dictionary
            fps: Frames per second for time calculations
        """
        super().__init__(config, fps)
        
        # Extract loitering-specific config
        self.cfg = config.get('loiter', {})
        
        # Loitering parameters
        self.time_seconds = self.cfg.get('time_seconds', 10)
        self.spatial_spread_px = self.cfg.get('spatial_spread_px', 50)
        self.movement_threshold_px = self.cfg.get('movement_threshold_px', 30)
        self.alert_interval_sec = self.cfg.get('alert_interval_sec', 30)
        
        # Tracking state
        self.loiter_flags = set()
        self.loiter_start_times = {}
        self.last_alert_times = {}
        self.person_zones = {}  # Track which zone each person is loitering in
        self.zone_counter = 0
        
        # Advanced analysis - store position history internally
        self.position_history = defaultdict(lambda: deque(maxlen=300))
        self.stationary_periods = defaultdict(list)
    
    def _update_position_history(self, tracked_objects: List[Dict]):
        """Update internal position history from tracked objects"""
        current_time = time.time()
        current_track_ids = set()
        
        for obj in tracked_objects:
            track_id = obj.get('track_id')
            if track_id is None:
                continue
                
            current_track_ids.add(track_id)
            
            # Extract position from different possible formats
            center = None
            if 'tlbr' in obj:
                center = self.center_from_tlbr(obj['tlbr'])
            elif 'bbox' in obj:
                # bbox format: [x, y, w, h]
                bbox = obj['bbox']
                center = (bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)
            elif 'center' in obj:
                center = obj['center']
            elif 'position' in obj:
                center = obj['position']
            elif 'x' in obj and 'y' in obj:
                center = (obj['x'], obj['y'])
            
            if center is not None:
                x, y = center
                self.position_history[track_id].append((x, y, current_time))
        
        # Remove history for inactive tracks
        inactive_ids = set(self.position_history.keys()) - current_track_ids
        for tid in inactive_ids:
            del self.position_history[tid]
    
    def calculate_movement_metrics(self, history: deque) -> Dict:
        """
        Calculate movement metrics for a person's position history
        
        Args:
            history: Deque of (x, y, timestamp) tuples
            
        Returns:
            Dictionary containing movement metrics
        """
        if len(history) < 2:
            return {
                'total_distance': 0.0,
                'average_speed': 0.0,
                'max_displacement': 0.0,
                'stationary_ratio': 1.0,
                'spatial_spread': 0.0,
                'duration': 0.0
            }
        
        coords = np.array([[p[0], p[1]] for p in history])
        timestamps = [p[2] for p in history]
        
        # Calculate total path distance
        distances = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        total_distance = np.sum(distances)
        
        # Calculate time span
        total_time = timestamps[-1] - timestamps[0]
        if total_time <= 0:
            total_time = 1e-6
        
        # Average speed
        average_speed = total_distance / total_time
        
        # Maximum displacement from starting position
        start_pos = coords[0]
        displacements = np.linalg.norm(coords - start_pos, axis=1)
        max_displacement = np.max(displacements)
        
        # Calculate spatial spread (bounding box diagonal)
        min_coords = np.min(coords, axis=0)
        max_coords = np.max(coords, axis=0)
        spatial_spread = np.linalg.norm(max_coords - min_coords)
        
        # Stationary ratio (percentage of time with minimal movement)
        movement_threshold = 5.0  # pixels per second
        stationary_count = 0
        
        for i in range(1, len(history)):
            prev_x, prev_y, prev_t = history[i-1]
            curr_x, curr_y, curr_t = history[i]
            
            dt = curr_t - prev_t
            if dt > 0:
                speed = np.hypot(curr_x - prev_x, curr_y - prev_y) / dt
                if speed < movement_threshold:
                    stationary_count += 1
        
        stationary_ratio = stationary_count / max(1, len(history) - 1)
        
        return {
            'total_distance': float(total_distance),
            'average_speed': float(average_speed),
            'max_displacement': float(max_displacement),
            'spatial_spread': float(spatial_spread),
            'stationary_ratio': float(stationary_ratio),
            'duration': float(total_time)
        }
    
    def detect_loitering_zones(self) -> Dict[int, List[int]]:
        """
        Detect zones where multiple people might be loitering
        
        Returns:
            Dictionary mapping zone_id to list of track_ids in that zone
        """
        zones = {}
        current_positions = {}
        
        # Get current positions for all people
        for tid, hist in self.position_history.items():
            if hist:
                x, y, _ = hist[-1]
                current_positions[tid] = (x, y)
        
        if len(current_positions) < 2:
            return zones
        
        # Group people by proximity
        zone_radius = self.spatial_spread_px * 2  # Larger radius for zone detection
        processed = set()
        zone_id = 0
        
        for tid, pos in current_positions.items():
            if tid in processed:
                continue
            
            # Find all people within zone radius
            zone_members = [tid]
            for other_tid, other_pos in current_positions.items():
                if other_tid != tid and other_tid not in processed:
                    distance = self.calculate_distance(pos, other_pos)
                    if distance <= zone_radius:
                        zone_members.append(other_tid)
            
            if len(zone_members) > 1:  # Only consider zones with multiple people
                zones[zone_id] = zone_members
                processed.update(zone_members)
                zone_id += 1
        
        return zones
    
    def analyze_loitering_behavior(self, tid: int, history: deque, timestamp: float) -> Tuple[bool, float, str]:
        """
        Analyze if a person is exhibiting loitering behavior
        
        Args:
            tid: Track ID
            history: Position history for the person
            timestamp: Current timestamp
            
        Returns:
            Tuple of (is_loitering, confidence, description)
        """
        if len(history) < 2:
            return False, 0.0, "Insufficient history"
        
        # Calculate duration
        duration = history[-1][2] - history[0][2]
        if duration < self.time_seconds:
            return False, 0.0, f"Duration too short: {duration:.1f}s < {self.time_seconds}s"
        
        # Calculate movement metrics
        metrics = self.calculate_movement_metrics(history)
        
        # Check spatial spread
        if metrics['spatial_spread'] >= self.spatial_spread_px:
            return False, 0.0, f"Too much movement: {metrics['spatial_spread']:.1f}px >= {self.spatial_spread_px}px"
        
        # Calculate confidence based on multiple factors
        base_confidence = 0.5
        
        # Duration factor (longer = more confident)
        duration_factor = min(0.3, duration / (self.time_seconds * 3))
        
        # Stationary factor (less movement = more confident)
        stationary_factor = metrics['stationary_ratio'] * 0.25
        
        # Spatial containment factor (smaller spread = more confident)
        containment_factor = max(0.0, 0.2 * (1.0 - metrics['spatial_spread'] / self.spatial_spread_px))
        
        confidence = base_confidence + duration_factor + stationary_factor + containment_factor
        confidence = min(0.95, confidence)
        
        # Generate description
        description = (f"Loitering for {duration:.1f}s in {metrics['spatial_spread']:.1f}px area "
                      f"(stationary: {metrics['stationary_ratio']:.1%})")
        
        return True, confidence, description
    
    def should_alert(self, tid: int, timestamp: float) -> bool:
        """
        Check if we should generate an alert for this person
        
        Args:
            tid: Track ID
            timestamp: Current timestamp
            
        Returns:
            True if alert should be generated
        """
        # Check if already flagged
        if tid in self.loiter_flags:
            # Check alert interval
            if tid in self.last_alert_times:
                time_since_last_alert = timestamp - self.last_alert_times[tid]
                if time_since_last_alert < self.alert_interval_sec:
                    return False  # Too soon for another alert
            
            # Update last alert time and allow alert
            self.last_alert_times[tid] = timestamp
            return True
        else:
            # First time detection
            self.loiter_flags.add(tid)
            self.loiter_start_times[tid] = timestamp
            self.last_alert_times[tid] = timestamp
            return True
    
    def cleanup_old_flags(self, active_track_ids: set, timestamp: float):
        """
        Clean up flags for people who are no longer being tracked
        
        Args:
            active_track_ids: Set of currently active track IDs
            timestamp: Current timestamp
        """
        # Remove flags for inactive tracks
        inactive_ids = self.loiter_flags - active_track_ids
        for tid in inactive_ids:
            self.loiter_flags.discard(tid)
            self.loiter_start_times.pop(tid, None)
            self.last_alert_times.pop(tid, None)
            self.person_zones.pop(tid, None)
        
        # Clean up old position history
        old_threshold = timestamp - (self.time_seconds * 2)  # Keep 2x the detection window
        for tid in list(self.position_history.keys()):
            if tid not in active_track_ids:
                continue
            else:
                # Remove old entries from history
                history = self.position_history[tid]
                while history and history[0][2] < old_threshold:
                    history.popleft()
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Main detection method for loitering behaviors
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of DetectionEvent objects
        """
        self.update_frame_count()
        
        # Update internal position history
        self._update_position_history(tracked_objects)
        
        detections = []
        timestamp = time.time()
        active_track_ids = {obj['track_id'] for obj in tracked_objects if obj.get('track_id') is not None}
        
        # Detect loitering zones
        loitering_zones = self.detect_loitering_zones()
        
        # Check each person for loitering behavior
        for tid, history in self.position_history.items():
            if len(history) < 2:
                continue
            
            # Analyze loitering behavior
            is_loitering, confidence, description = self.analyze_loitering_behavior(
                tid, history, timestamp
            )
            
            if is_loitering and self.should_alert(tid, timestamp):
                # Check if person is in a loitering zone
                zone_info = ""
                for zone_id, zone_members in loitering_zones.items():
                    if tid in zone_members:
                        self.person_zones[tid] = zone_id
                        if len(zone_members) > 1:
                            other_members = [m for m in zone_members if m != tid]
                            zone_info = f" (zone {zone_id} with IDs: {other_members})"
                        break
                
                # Calculate enhanced metrics
                metrics = self.calculate_movement_metrics(history)
                
                # Create detection event
                detection = DetectionEvent(
                    event_type="loitering",
                    confidence=confidence,
                    track_ids=[tid],
                    description=description + zone_info,
                    detected=True,
                    timestamp=timestamp,
                    metadata={
                        'duration': metrics['duration'],
                        'spatial_spread': metrics['spatial_spread'],
                        'stationary_ratio': metrics['stationary_ratio'],
                        'average_speed': metrics['average_speed'],
                        'zone_id': self.person_zones.get(tid),
                        'zone_members': loitering_zones.get(self.person_zones.get(tid, -1), []),
                        'total_distance': metrics['total_distance'],
                        'max_displacement': metrics['max_displacement']
                    }
                )
                
                detections.append(detection)
        
        # Clean up old flags and data
        self.cleanup_old_flags(active_track_ids, timestamp)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current loitering detector status"""
        timestamp = time.time()
        
        loitering_people = []
        for tid in self.loiter_flags:
            start_time = self.loiter_start_times.get(tid, timestamp)
            duration = timestamp - start_time
            last_alert = self.last_alert_times.get(tid, 0)
            time_since_alert = timestamp - last_alert
            
            loitering_people.append({
                'track_id': tid,
                'duration': duration,
                'time_since_last_alert': time_since_alert,
                'zone_id': self.person_zones.get(tid)
            })
        
        return {
            'active_loiterers': len(self.loiter_flags),
            'loitering_details': loitering_people,
            'tracked_histories': len(self.position_history),
            'parameters': {
                'time_seconds': self.time_seconds,
                'spatial_spread_px': self.spatial_spread_px,
                'alert_interval_sec': self.alert_interval_sec
            }
        }
    
    def reset(self):
        """Reset all loitering state"""
        super().reset()
        self.loiter_flags.clear()
        self.loiter_start_times.clear()
        self.last_alert_times.clear()
        self.person_zones.clear()
        self.position_history.clear()
        self.stationary_periods.clear()
        self.zone_counter = 0