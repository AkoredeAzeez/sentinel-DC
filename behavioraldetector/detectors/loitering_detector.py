"""
Loitering detection - identifies when people stay in the same area too long.
"""
from typing import List, Dict, Set
from collections import defaultdict, deque
import numpy as np

from .base_detector import BaseDetector, DetectionEvent
from utils import now_ts, dump_event


class LoiteringDetector(BaseDetector):
    """Detects loitering behavior based on position history"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize loitering detector
        
        Args:
            config: Configuration dictionary
            fps: Frames per second
        """
        super().__init__(config, fps)
        
        # Position tracking
        self.positions = defaultdict(lambda: deque(maxlen=300))
        self.loiter_flags: Set[int] = set()
        
        # Configuration
        loiter_config = config.get('loiter', {})
        self.time_threshold = loiter_config.get('time_seconds', 10)
        self.spatial_spread_threshold = loiter_config.get('spatial_spread_px', 50)
    
    def update_positions(self, tracked_objects: List[Dict]):
        """Update position history for tracked objects"""
        self.update_frame_count()
        timestamp = now_ts()
        
        for obj in tracked_objects:
            track_id = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.positions[track_id].append((cx, cy, timestamp))
    
    def check_loitering(self, track_id: int) -> bool:
        """
        Check if a person is loitering
        
        Args:
            track_id: ID of the person to check
            
        Returns:
            True if person is loitering, False otherwise
        """
        history = self.positions[track_id]
        if len(history) < 2:
            return False
        
        # Check duration
        duration = history[-1][2] - history[0][2]
        if duration < self.time_threshold:
            return False
        
        # Check spatial spread
        coords = np.array([[p[0], p[1]] for p in history])
        spread = np.linalg.norm(coords.max(axis=0) - coords.min(axis=0))
        
        return spread < self.spatial_spread_threshold
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """Analyze for loitering behavior"""
        self.update_positions(tracked_objects)
        events = []
        
        for obj in tracked_objects:
            track_id = obj["track_id"]
            
            if self.check_loitering(track_id) and track_id not in self.loiter_flags:
                event = DetectionEvent(
                    event_type="loitering",
                    confidence=0.8,
                    track_ids=[track_id],
                    description=f"Person {track_id} loitering for {self.time_threshold}+ seconds",
                    timestamp=now_ts()
                )
                events.append(event)
                self.loiter_flags.add(track_id)
                
                # Log event
                ev = {"type": "loitering", "track_id": track_id, "ts": now_ts()}
                dump_event(ev)
        
        # Clean up flags for objects no longer tracked
        current_ids = {obj["track_id"] for obj in tracked_objects}
        self.loiter_flags = {tid for tid in self.loiter_flags if tid in current_ids}
        
        return events