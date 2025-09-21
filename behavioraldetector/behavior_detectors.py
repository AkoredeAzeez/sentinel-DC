"""
Main Behavior Manager
Coordinates all behavior detection modules and provides unified interface
"""

import numpy as np
import cv2
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
from utils import now_ts, dump_event

# Import all detection modules
from tailgating_detector import TailgatingDetector, TailgateDetection
from clustering_detector import ClusteringDetector, ClusteringDetection
from sudden_movement_detector import SuddenMovementDetector, SuddenMovementDetection
# Assuming loitering_detector exists with similar structure
from loitering_detector import LoiteringDetector, LoiteringDetection

from geofence import Geofence
from geofence.geofence1 import InteractivePolygonGeofence

class EventType(Enum):
    VALID_ENTRY = "valid_entry"
    TAILGATING = "tailgating"
    GROUP_TAILGATING = "group_tailgating"
    DOOR_HELD_OPEN = "door_held_open"
    FORCED_ENTRY = "forced_entry"
    CLUSTERING = "clustering"
    SUSPICIOUS_FOLLOWING = "suspicious_following"
    GEOFENCE_BREACH = "geofence_breach"
    LOITERING = "loitering"
    SUDDEN_MOVEMENT = "sudden_movement"
    SUDDEN_ACCELERATION = "sudden_acceleration"
    SUDDEN_DECELERATION = "sudden_deceleration"
    SUDDEN_DIRECTION_CHANGE = "sudden_direction_change"
    ERRATIC_MOVEMENT = "erratic_movement"
    STATIONARY_TO_MOVING = "stationary_to_moving"
    SUSPICIOUS_ENTRY = "suspicious_entry"

@dataclass
class BehaviorEvent:
    """Unified event structure for all behavior detections"""
    event_type: str
    track_ids: List[int]
    confidence: float
    description: str
    timestamp: float
    detector: str
    metadata: Optional[Dict] = None

class BehaviorManager:
    """
    Main behavior analysis coordinator that manages all detection modules
    """
    
    def __init__(self, cfg, fps, mode="assume_first_authorized", video_source=None, 
                 door_geofence_points=None, frame_width=640, frame_height=480):
        """
        Initialize BehaviorManager with all detection modules
        
        Args:
            cfg: Configuration dictionary for all modules
            fps: Frames per second
            mode: Tailgating detection mode ("assume_first_authorized" or "pure_proximity")
            video_source: Video source for interactive geofence creation
            door_geofence_points: Pre-defined door geofence points
            frame_width: Frame width for geofence
            frame_height: Frame height for geofence
        """
        self.cfg = cfg
        self.fps = fps
        self.mode = mode
        self.frame_count = 0
        self.video_source = video_source
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Initialize door geofence
        self.door_geofence = None
        self.setup_geofence(door_geofence_points)
        
        # Initialize all detection modules
        self.tailgating_detector = TailgatingDetector(
            cfg=cfg, 
            fps=fps, 
            mode=mode,
            door_geofence=self.door_geofence,
            frame_width=frame_width,
            frame_height=frame_height
        )
        
        self.clustering_detector = ClusteringDetector(cfg=cfg, fps=fps)
        self.sudden_movement_detector = SuddenMovementDetector(cfg=cfg, fps=fps)
        self.loitering_detector = LoiteringDetector(cfg=cfg, fps=fps)
        
        # Position tracking for all modules
        self.positions = defaultdict(lambda: deque(maxlen=300))
        
        # Event tracking
        self.recent_events = deque(maxlen=100)
        self.event_history = defaultdict(list)
        
        # Active alerts tracking
        self.active_alerts = []
        
        print(f"BehaviorManager initialized with mode: {mode}")
        print(f"Geofence status: {'Enabled' if self.door_geofence else 'Disabled'}")
    
    def setup_geofence(self, door_geofence_points):
        """Setup door geofence for tailgating detection"""
        if door_geofence_points:
            # Use pre-defined geofence points
            self.door_geofence = Geofence(self.frame_width, self.frame_height)
            self.door_geofence.points = door_geofence_points
            print(f"Door geofence initialized with {len(door_geofence_points)} points")
        elif self.video_source:
            # Create geofence interactively
            self.setup_door_geofence_interactively()
        else:
            print("Warning: No door geofence defined. Tailgating will use fallback Y-threshold method.")
    
    def setup_door_geofence_interactively(self):
        """Setup door geofence interactively using video source"""
        if not self.video_source:
            print("No video source provided for interactive geofence creation")
            return False
            
        print("Setting up door geofence interactively...")
        interactive_geofence = InteractivePolygonGeofence(
            self.video_source, 
            self.frame_width, 
            self.frame_height
        )
        
        if interactive_geofence.create_interactively():
            self.door_geofence = interactive_geofence
            # Update tailgating detector with the new geofence
            self.tailgating_detector.set_door_geofence(self.door_geofence)
            print(f"Door geofence created successfully with {len(self.door_geofence.points)} points")
            return True
        else:
            print("Failed to create door geofence interactively")
            return False
    
    def set_door_geofence_points(self, points: List[Tuple[int, int]]):
        """Set door geofence points manually"""
        if not self.door_geofence:
            self.door_geofence = Geofence(self.frame_width, self.frame_height)
        self.door_geofence.points = points
        self.tailgating_detector.set_door_geofence(self.door_geofence)
        print(f"Door geofence updated with {len(points)} points")
    
    def center_from_tlbr(self, tlbr):
        """Extract center point from bounding box"""
        y1, x1, y2, x2 = tlbr
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy
    
    def update_tracks(self, tracked_objs):
        """Update position tracking for all objects"""
        self.frame_count += 1
        ts = now_ts()
        
        # Update position history for all detectors
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            
            # Update position history
            self.positions[tid].append((cx, cy, ts))
        
        # Update frame count in all detectors
        self.tailgating_detector.update_frame_count(self.frame_count)
        
        # Update tailgating detector with object data
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.tailgating_detector.update_person_tracking(tid, cx, cy, tlbr)
    
    def convert_detection_to_event(self, detection, detector_name) -> BehaviorEvent:
        """Convert a detection result to a unified behavior event"""
        return BehaviorEvent(
            event_type=detection.event_type,
            track_ids=detection.track_ids if isinstance(detection.track_ids, list) else [detection.track_ids],
            confidence=detection.confidence,
            description=detection.description,
            timestamp=now_ts(),
            detector=detector_name,
            metadata=getattr(detection, 'metadata', None)
        )
    
    def run_tailgating_detection(self, tracked_objs) -> List[BehaviorEvent]:
        """Run tailgating detection and convert results"""
        events = []
        tailgate_detections = self.tailgating_detector.detect(tracked_objs)
        
        for detection in tailgate_detections:
            if detection.detected:
                event = self.convert_detection_to_event(detection, "tailgating")
                events.append(event)
        
        return events
    
    def run_clustering_detection(self) -> List[BehaviorEvent]:
        """Run clustering detection and convert results"""
        events = []
        cluster_detections = self.clustering_detector.detect(self.positions)
        
        for detection in cluster_detections:
            if detection.detected:
                event = self.convert_detection_to_event(detection, "clustering")
                events.append(event)
        
        return events
    
    def run_sudden_movement_detection(self) -> List[BehaviorEvent]:
        """Run sudden movement detection and convert results"""
        events = []
        movement_detections = self.sudden_movement_detector.detect(self.positions)
        
        for detection in movement_detections:
            if detection.detected:
                event = self.convert_detection_to_event(detection, "sudden_movement")
                events.append(event)
        
        return events
    
    def run_loitering_detection(self) -> List[BehaviorEvent]:
        """Run loitering detection and convert results"""
        events = []
        loitering_detections = self.loitering_detector.detect(self.positions)
        
        for detection in loitering_detections:
            if detection.detected:
                event = self.convert_detection_to_event(detection, "loitering")
                events.append(event)
        
        return events
    
    def filter_duplicate_events(self, events: List[BehaviorEvent]) -> List[BehaviorEvent]:
        """Filter out duplicate or redundant events"""
        if not events:
            return events
        
        filtered_events = []
        seen_combinations = set()
        
        for event in events:
            # Create a key for duplicate detection
            key = (
                event.event_type,
                tuple(sorted(event.track_ids)),
                event.detector
            )
            
            # Check if we've seen this combination recently
            if key not in seen_combinations:
                filtered_events.append(event)
                seen_combinations.add(key)
        
        return filtered_events
    
    def prioritize_events(self, events: List[BehaviorEvent]) -> List[BehaviorEvent]:
        """Prioritize events by importance and confidence"""
        if not events:
            return events
        
        # Define priority order (higher number = higher priority)
        priority_map = {
            "forced_entry": 10,
            "suspicious_entry": 9,
            "tailgating": 8,
            "group_tailgating": 7,
            "door_held_open": 6,
            "sudden_acceleration": 5,
            "erratic_movement": 4,
            "clustering": 3,
            "sudden_direction_change": 2,
            "loitering": 1,
            "valid_entry": 0
        }
        
        # Sort by priority, then by confidence
        def sort_key(event):
            priority = priority_map.get(event.event_type, 0)
            return (priority, event.confidence)
        
        return sorted(events, key=sort_key, reverse=True)
    
    def analyze(self, tracked_objs) -> List[Dict]:
        """
        Main analysis method - coordinates all detection modules
        
        Args:
            tracked_objs: List of tracked objects with 'track_id' and 'tlbr' keys
            
        Returns:
            List of event dictionaries compatible with existing system
        """
        # Update position tracking
        self.update_tracks(tracked_objs)
        
        # Run all detection modules
        all_events = []
        
        # Tailgating detection
        all_events.extend(self.run_tailgating_detection(tracked_objs))
        
        # Clustering detection
        all_events.extend(self.run_clustering_detection())
        
        # Sudden movement detection
        all_events.extend(self.run_sudden_movement_detection())
        
        # Loitering detection
        all_events.extend(self.run_loitering_detection())
        
        # Filter duplicates and prioritize
        filtered_events = self.filter_duplicate_events(all_events)
        prioritized_events = self.prioritize_events(filtered_events)
        
        # Convert to legacy format and dump events
        legacy_events = []
        for event in prioritized_events:
            # Convert to legacy dictionary format
            legacy_event = {
                "type": event.event_type,
                "ts": event.timestamp,
                "confidence": event.confidence,
                "description": event.description
            }
            
            # Handle single vs multiple track IDs
            if len(event.track_ids) == 1:
                legacy_event["track_id"] = event.track_ids[0]
            else:
                legacy_event["track_ids"] = event.track_ids
            
            # Add metadata if available
            if event.metadata:
                legacy_event["metadata"] = event.metadata
            
            # Dump event using existing utility
            dump_event(legacy_event)
            legacy_events.append(legacy_event)
            
            # Store in recent events
            self.recent_events.append(event)
            self.event_history[event.event_type].append(event)
        
        return legacy_events
    
    def register_entry_line(self, tid):
        """
        Legacy method for backward compatibility with existing tailgating detection
        
        Args:
            tid: Track ID that crossed entry line
            
        Returns:
            Tuple of (is_tailgating, involved_track_ids)
        """
        return self.tailgating_detector.register_entry_line(tid)
    
    def get_comprehensive_status(self) -> Dict:
        """Get comprehensive status from all detection modules"""
        return {
            'frame_count': self.frame_count,
            'mode': self.mode,
            'tracked_objects': len(self.positions),
            'geofence_enabled': self.door_geofence is not None,
            'recent_events_count': len(self.recent_events),
            'detectors': {
                'tailgating': self.tailgating_detector.get_status(),
                'clustering': self.clustering_detector.get_status(),
                'sudden_movement': self.sudden_movement_detector.get_status(),
                'loitering': self.loitering_detector.get_status()
            }
        }
    
    def get_door_geofence_visualization(self, frame):
        """Draw the door geofence on a frame for visualization"""
        if not self.door_geofence or not self.door_geofence.points:
            return frame
        
        # Use the geofence's built-in draw method
        self.door_geofence.draw_geofence(frame)
        
        # Add door zone label
        if len(self.door_geofence.points) > 0:
            center_x = int(np.mean([p[0] for p in self.door_geofence.points]))
            center_y = int(np.mean([p[1] for p in self.door_geofence.points]))
            cv2.putText(frame, "DOOR ZONE", (center_x - 40, center_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def get_geofence_status(self):
        """Get current status of people in door geofence"""
        if hasattr(self.tailgating_detector, 'get_geofence_status'):
            return {
                'people_in_door_geofence': list(self.tailgating_detector.people_in_door_geofence),
                'door_open_since_frame': self.tailgating_detector.door_open_since_frame,
                'door_open_duration_seconds': (
                    (self.frame_count - self.tailgating_detector.door_open_since_frame) / self.fps 
                    if self.tailgating_detector.door_open_since_frame else 0
                ),
                'geofence_defined': self.door_geofence is not None and hasattr(self.door_geofence, 'points'),
                'total_tracked_people': len(self.tailgating_detector.tailgate_persons)
            }
        return {
            'geofence_defined': self.door_geofence is not None,
            'total_tracked_people': len(self.positions)
        }
    
    def reset_all_detectors(self):
        """Reset all detection modules"""
        self.tailgating_detector.reset() if hasattr(self.tailgating_detector, 'reset') else None
        self.clustering_detector.reset() if hasattr(self.clustering_detector, 'reset') else None
        self.sudden_movement_detector.reset() if hasattr(self.sudden_movement_detector, 'reset') else None
        self.loitering_detector.reset() if hasattr(self.loitering_detector, 'reset') else None
        
        # Clear local tracking data
        self.positions.clear()
        self.recent_events.clear()
        self.event_history.clear()
        self.active_alerts.clear()
        self.frame_count = 0
        
        print("All behavior detectors reset")
    
    def get_recent_events(self, limit=10) -> List[BehaviorEvent]:
        """Get recent events from all detectors"""
        return list(self.recent_events)[-limit:]
    
    def get_events_by_type(self, event_type: str) -> List[BehaviorEvent]:
        """Get all events of a specific type"""
        return self.event_history.get(event_type, [])
    
    def get_events_for_track(self, track_id: int) -> List[BehaviorEvent]:
        """Get all events involving a specific track ID"""
        track_events = []
        for event in self.recent_events:
            if track_id in event.track_ids:
                track_events.append(event)
        return track_events


# Configuration functions for different modes
def get_comprehensive_config():
    """Get comprehensive configuration for all detection modules"""
    return {
        'tailgating': {
            'distance_threshold': 120.0,
            'time_threshold': 2.0,
            'following_distance': 150.0,
            'group_formation_time': 3.0,
            'suspicious_gap': 1.0,
            'authorized_timeout': 5.0,
            'door_open_timeout': 8.0,
            'door_alert_interval': 10.0,
            'time_window_sec': 5.0,
            'door_threshold_y': 300  # Fallback threshold
        },
        'clustering': {
            'group_size': 2,
            'radius_px': 100,
            'duration_sec': 3.0,
            'time_threshold': 120.0
        },
        'sudden_movement': {
            'vel_threshold_px_per_sec': 200,
            'acceleration_threshold': 150,
            'direction_change_threshold': 90,
            'erratic_movement_window': 2.0,
            'min_movement_distance': 10
        },
        'loitering': {
            'time_seconds': 10,
            'spatial_spread_px': 50,
            'min_positions': 30,
            'movement_threshold': 20
        }
    }

def get_assume_first_authorized_config():
    """Configuration optimized for assume_first_authorized mode"""
    config = get_comprehensive_config()
    # Adjust tailgating parameters for this mode
    config['tailgating'].update({
        'distance_threshold': 120.0,
        'time_threshold': 2.0,
        'door_open_timeout': 10.0,
        'authorized_timeout': 6.0
    })
    return config

def get_pure_proximity_config():
    """Configuration optimized for pure_proximity mode"""
    config = get_comprehensive_config()
    # Adjust parameters for more sensitive proximity detection
    config['tailgating'].update({
        'distance_threshold': 100.0,
        'time_threshold': 1.5,
        'following_distance': 120.0,
        'group_formation_time': 2.5,
        'suspicious_gap': 0.8
    })
    config['clustering'].update({
        'radius_px': 80,
        'duration_sec': 2.0
    })
    return config


# Example usage
if __name__ == "__main__":
    # Example 1: With interactive geofence creation
    cfg1 = get_assume_first_authorized_config()
    behavior_manager1 = BehaviorManager(
        cfg1, 
        fps=30, 
        mode="assume_first_authorized",
        video_source=0,  # Webcam for interactive creation
        frame_width=640, 
        frame_height=480
    )
    
    # Example 2: With pre-defined geofence points
    door_points = [(100, 200), (300, 200), (300, 400), (100, 400)]
    cfg2 = get_pure_proximity_config()
    behavior_manager2 = BehaviorManager(
        cfg2,
        fps=30,
        mode="pure_proximity",
        door_geofence_points=door_points,
        frame_width=640,
        frame_height=480
    )
    
    # Example 3: Without geofence (fallback mode)
    cfg3 = get_comprehensive_config()
    behavior_manager3 = BehaviorManager(
        cfg3,
        fps=30,
        mode="assume_first_authorized",
        frame_width=640,
        frame_height=480
    )
    
    print("BehaviorManager examples initialized!")
    print("Status 1:", behavior_manager1.get_comprehensive_status())
    print("Status 2:", behavior_manager2.get_comprehensive_status())
    print("Status 3:", behavior_manager3.get_comprehensive_status())