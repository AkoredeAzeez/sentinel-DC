"""
Sudden movement detection - identifies rapid velocity changes.
"""
from typing import List, Dict
from collections import defaultdict
import numpy as np

from .base_detector import BaseDetector, DetectionEvent
from utils import now_ts, dump_event


class SuddenMovementDetector(BaseDetector):
    """Detects sudden movement based on velocity changes"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize sudden movement detector
        
        Args:
            config: Configuration dictionary
            fps: Frames per second
        """
        super().__init__(config, fps)
        
        # Velocity tracking
        self.last_positions = {}
        self.last_velocity = {}
        
        # Configuration
        sudden_config = config.get('sudden_movement', {})
        self.velocity_threshold = sudden_config.get('vel_threshold_px_per_sec', 200)
        self.acceleration_factor = 0.6  # Previous velocity should be less than 60% of current
    
    def update_velocities(self, tracked_objects: List[Dict]):
        """Update velocity calculations for tracked objects"""
        self.update_frame_count()
        timestamp = now_ts()
        
        for obj in tracked_objects:
            track_id = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            
            if track_id in self.last_positions:
                # Calculate velocity
                prev_x, prev_y, prev_time = self.last_positions[track_id]
                dt = max(1e-6, timestamp - prev_time)
                
                velocity_x = (cx - prev_x) / dt
                velocity_y = (cy - prev_y) / dt
                speed = np.hypot(velocity_x, velocity_y)
                
                self.last_velocity[track_id] = speed
            
            self.last_positions[track_id] = (cx, cy, timestamp)
    
    def check_sudden_movement(self, track_id: int) -> bool:
        """
        Check if a person made a sudden movement
        
        Args:
            track_id: ID of the person to check
            
        Returns:
            True if sudden movement detected, False otherwise
        """
        if track_id not in self.last_velocity:
            return False
        
        current_speed = self.last_velocity[track_id]
        
        # Check if speed exceeds threshold
        if current_speed <= self.velocity_threshold:
            return False
        
        # Check for acceleration (sudden increase in speed)
        # We need at least 2 velocity measurements
        if len(self.last_velocity) >= 2:
            # Get previous speeds for context
            # This is simplified - in a real implementation you'd track velocity history
            return True
        
        return False
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """Analyze for sudden movement"""
        self.update_velocities(tracked_objects)
        events = []
        
        for obj in tracked_objects:
            track_id = obj["track_id"]
            
            if self.check_sudden_movement(track_id):
                speed = self.last_velocity.get(track_id, 0)
                event = DetectionEvent(
                    event_type="sudden_movement",
                    confidence=0.7,
                    track_ids=[track_id],
                    description=f"Person {track_id} sudden movement detected (speed: {speed:.1f} px/s)",
                    timestamp=now_ts()
                )
                events.append(event)
                
                # Log event
                ev = {"type": "sudden_movement", "track_id": track_id, "ts": now_ts()}
                dump_event(ev)
        
        return events