"""
Base detector class for all behavioral detection algorithms.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional, Callable, TypedDict
from dataclasses import dataclass
from enum import Enum
from cv2.typing import MatLike
import math

from .timer import Timer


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


class TrackedObject(TypedDict):
    track_id: int
    tlbr: Tuple[float, float, float, float]
    conf: float
    cls: int


class BaseDetector(ABC):
    """Base class for all behavior detectors"""
    debug_overlay: Optional[Callable[[MatLike], MatLike]]
    
    def __init__(self, config: Dict[str, Any], timer: Timer):
        """
        Initialize base detector
        
        Args:
            config: Configuration dictionary for this detector
            timer: Timer object for time calculations
        """
        self.config = config
        self.timer = timer
        self.debug_overlay = None
        
    @abstractmethod
    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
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
    
    def reset(self):
        pass