"""
Loitering Detection Module
Handles detection of people staying in one area for extended periods
"""

import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from utils import now_ts

@dataclass
class LoiteringDetection:
    """Detection result for loitering behaviors"""
    detected: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str
    metadata: Optional[Dict] = None

class LoiteringDetector:
    """Detects when people stay in one area for too long (loitering behavior)"""
    
    def __init__(self, cfg, fps):
        """
        Initialize LoiteringDetector
        
        Args:
            cfg: Configuration dictionary with loitering parameters
            fps: Frames per second for time calculations
        """
        self.cfg = cfg.get('loiter', {})
        self.fps = fps
        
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
        
        # Advanced analysis
        self.movement_history = defaultdict(deque)
        self.stationary_periods = defaultdict(list)
    
    def calculate_movement_metrics(self, history) -> Dict:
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
                'stationary_ratio': 1.0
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
    
    def detect_loitering_zones(self, positions) -> Dict[int, List[int]]:
        """
        Detect zones where multiple people might be loitering
        
        Args:
            positions: Dictionary of position histories
            
        Returns:
            Dictionary mapping zone_id to list of track_ids in that zone
        """
        zones = {}
        current_positions = {}
        
        # Get current positions for all people
        for tid, hist in positions.items():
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
                    distance = np.hypot(pos[0] - other_pos[0], pos[1] - other_pos[1])
                    if distance <= zone_radius:
                        zone_members.append(other_tid)
            
            if len(zone_members) > 1:  # Only consider zones with multiple people
                zones[zone_id] = zone_members
                processed.update(zone_members)
                zone_id += 1
        
        return zones
    
    def analyze_loitering_behavior(self, tid, history, timestamp) -> Tuple[bool, float, str]:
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
    
    def should_alert(self, tid, timestamp) -> bool:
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
    
    def cleanup_old_flags(self, active_track_ids, timestamp):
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
        
        # Clean up old movement history
        old_threshold = timestamp - (self.time_seconds * 2)  # Keep 2x the detection window
        for tid in list(self.movement_history.keys()):
            if tid not in active_track_ids:
                del self.movement_history[tid]
            else:
                # Remove old entries from history
                history = self.movement_history[tid]
                while history and history[0][2] < old_threshold:
                    history.popleft()
    
    def detect(self, positions) -> List[LoiteringDetection]:
        """
        Main detection method for loitering behaviors
        
        Args:
            positions: Dictionary of {track_id: deque of (x, y, timestamp) tuples}
            
        Returns:
            List of LoiteringDetection objects
        """
        detections = []
        timestamp = now_ts()
        active_track_ids = set(positions.keys())
        
        # Update movement history
        for tid, history in positions.items():
            if history:
                recent_pos = list(history)[-10:]  # Keep last 10 positions for movement analysis
                self.movement_history[tid] = deque(recent_pos, maxlen=300)
        
        # Detect loitering zones
        loitering_zones = self.detect_loitering_zones(positions)
        
        # Check each person for loitering behavior
        for tid, history in positions.items():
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
                
                # Create detection
                detection = LoiteringDetection(
                    detected=True,
                    confidence=confidence,
                    event_type="loitering",
                    track_ids=[tid],
                    description=description + zone_info,
                    metadata={
                        'duration': metrics['duration'],
                        'spatial_spread': metrics['spatial_spread'],
                        'stationary_ratio': metrics['stationary_ratio'],
                        'average_speed': metrics['average_speed'],
                        'zone_id': self.person_zones.get(tid),
                        'zone_members': loitering_zones.get(self.person_zones.get(tid, -1), [])
                    }
                )
                
                detections.append(detection)
        
        # Clean up old flags and data
        self.cleanup_old_flags(active_track_ids, timestamp)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current loitering detector status"""
        timestamp = now_ts()
        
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
            'tracked_movement_histories': len(self.movement_history),
            'parameters': {
                'time_seconds': self.time_seconds,
                'spatial_spread_px': self.spatial_spread_px,
                'alert_interval_sec': self.alert_interval_sec
            }
        }
    
    def reset(self):
        """Reset all loitering state"""
        self.loiter_flags.clear()
        self.loiter_start_times.clear()
        self.last_alert_times.clear()
        self.person_zones.clear()
        self.movement_history.clear()
        self.stationary_periods.clear()
        self.zone_counter = 0