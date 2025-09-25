"""
Base detector class for all behavioral detection algorithms.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np
import math


class EventType(Enum):
    """Event types for behavioral detection"""
    VALID_ENTRY = "valid_entry"
    TAILGATING = "tailgating"
    GROUP_TAILGATING = "group_tailgating"
    DOOR_HELD_OPEN = "door_held_open"
    FORCED_ENTRY = "forced_entry"
    CLUSTERING = "clustering"
    LOITERING = "loitering"
    SUDDEN_MOVEMENT = "sudden_movement"
    SUSPICIOUS_FOLLOWING = "suspicious_following"
    GEOFENCE_BREACH = "geofence_breach"


@dataclass
class DetectionEvent:
    """Standardized detection event result"""
    event_type: str
    confidence: float
    track_ids: List[int]
    description: str
    detected: bool = False
    timestamp: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseDetector(ABC):
    """Base class for all behavior detectors"""
    
    def __init__(self, config: Dict[str, Any], fps: float):
        """
        Initialize base detector
        
        Args:
            config: Configuration dictionary for this detector
            fps: Frames per second for time calculations
        """
        self.config = config
        self.fps = fps
        self.frame_count = 0
        
    def update_frame_count(self):
        """Increment frame counter"""
        self.frame_count += 1
        
    @abstractmethod
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Analyze tracked objects and return detection events
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of DetectionEvent objects
        """
        pass
    
    @staticmethod
    def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    @staticmethod
    def center_from_tlbr(tlbr: Tuple[float, float, float, float]) -> Tuple[int, int]:
        """Extract center point from top-left-bottom-right coordinates"""
        y1, x1, y2, x2 = tlbr
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy
    
    def frames_to_seconds(self, frames: int) -> float:
        """Convert frame count to seconds"""
        return frames / self.fps
    
    def seconds_to_frames(self, seconds: float) -> int:
        """Convert seconds to frame count"""
        return int(seconds * self.fps)
    
    def reset(self):
        pass