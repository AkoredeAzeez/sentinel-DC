"""
Base detector class for all behavioral detection algorithms.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional, Callable, TypedDict
from dataclasses import dataclass
from enum import Enum
from cv2.typing import MatLike
import math
import numpy as np

from .timer import Timer
from .depth_utils import DepthEstimator, ScaleNormalizer, DistanceInvariantFeatures, CameraIntrinsics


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
        
        # Initialize depth estimation if enabled
        self.depth_enabled = config.get('depth', {}).get('enabled', False)
        if self.depth_enabled:
            self._init_depth_estimation(config.get('depth', {}))
        else:
            self.depth_estimator = None
            self.scale_normalizer = None
            self.distance_invariant_features = None
    
    def _init_depth_estimation(self, depth_config: Dict[str, Any]):
        """Initialize depth estimation components"""
        # Camera intrinsics
        camera_config = depth_config.get('camera', {})
        if 'focal_length' in camera_config:
            intrinsics = CameraIntrinsics(
                focal_length=camera_config['focal_length'],
                sensor_width=camera_config.get('sensor_width', 0),
                sensor_height=camera_config.get('sensor_height', 0),
                principal_point=tuple(camera_config.get('principal_point', (640, 360)))
            )
        else:
            # Default: assume 60 degree FOV for 1280x720
            intrinsics = CameraIntrinsics.from_fov(60, 1280, 720)
        
        # Known object heights
        known_heights = depth_config.get('known_heights', {
            'person': 1.7,
            'car': 1.5,
            'bicycle': 1.2
        })
        
        # Initialize components
        self.depth_estimator = DepthEstimator(intrinsics, known_heights)
        self.scale_normalizer = ScaleNormalizer(self.depth_estimator)
        self.distance_invariant_features = DistanceInvariantFeatures(
            self.depth_estimator, self.scale_normalizer
        )
    
    def get_depth_estimate(self, tracked_object: TrackedObject,
                          pose_keypoints: Optional[np.ndarray] = None) -> Optional[Any]:
        """
        Get depth estimate for a tracked object
        
        Args:
            tracked_object: Tracked object with bbox
            pose_keypoints: Optional pose keypoints for more accurate estimation
            
        Returns:
            DepthEstimate object or None
        """
        if not self.depth_enabled or not self.depth_estimator:
            return None
            
        bbox = tracked_object.get('tlbr')
        if not bbox:
            return None
            
        obj_class = tracked_object.get('cls', 0)
        class_name = 'person' if obj_class == 0 else f'class_{obj_class}'
        
        if pose_keypoints is not None:
            return self.depth_estimator.estimate_depth_from_pose(pose_keypoints, class_name)
        else:
            return self.depth_estimator.estimate_depth_from_bbox(bbox, class_name)
    
    def normalize_pixel_velocity(self, pixel_velocity: Tuple[float, float], 
                               depth_estimate: Any, time_delta: float) -> Tuple[float, float]:
        """
        Convert pixel velocity to real-world velocity
        
        Args:
            pixel_velocity: (vx, vy) in pixels/frame
            depth_estimate: DepthEstimate object
            time_delta: Time between frames in seconds
            
        Returns:
            (vx, vy) in m/s
        """
        if not self.depth_enabled or not self.scale_normalizer or not depth_estimate:
            return pixel_velocity
            
        return self.scale_normalizer.normalize_velocity(pixel_velocity, depth_estimate, time_delta)
    
    def normalize_pixel_speed(self, pixel_speed: float, 
                            depth_estimate: Any, time_delta: float) -> float:
        """
        Convert pixel speed to real-world speed
        
        Args:
            pixel_speed: Speed in pixels/frame
            depth_estimate: DepthEstimate object
            time_delta: Time between frames in seconds
            
        Returns:
            Speed in m/s
        """
        if not self.depth_enabled or not self.scale_normalizer or not depth_estimate:
            return pixel_speed
            
        return self.scale_normalizer.normalize_speed(pixel_speed, depth_estimate, time_delta)
        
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