"""
Refactored Behavior Manager - orchestrates multiple specialized detectors.
Updated to use refactored LoiteringDetector that follows BaseDetector interface.
"""
from typing import Iterable, List, Dict, Any
from collections import deque
import time
from detectors import (
    BaseDetector, 
    TailgatingDetector, 
    ClusteringDetector,
    LoiteringDetector,  # Now follows BaseDetector interface
    SuddenMovementDetector
)
from detectors.base_detector import DetectionEvent
from geofence.interactive import InteractivePolygonGeofence


class BehaviorManager:
    """
    Orchestrates multiple behavior detectors for comprehensive analysis.
    
    This refactored version follows the Single Responsibility Principle by
    delegating specific detection tasks to specialized detector classes.
    All detectors now follow the BaseDetector interface for consistency.
    """
    
    def __init__(self, config: Dict[str, Any], fps: float, 
                 mode: str = "assume_first_authorized", 
                 video_source=None, door_geofence_points=None,
                 frame_width: int = 640, frame_height: int = 480):
        """
        Initialize behavior manager with specialized detectors
        
        Args:
            config: Configuration dictionary for all detectors
            fps: Frames per second
            mode: Tailgating detection mode
            video_source: Video source for interactive geofence creation
            door_geofence_points: Pre-defined door geofence points
            frame_width: Frame width for geofence
            frame_height: Frame height for geofence
        """
        self.config = config
        self.fps = fps
        self.frame_count = 0
        
        # Initialize specialized detectors list
        self.detectors: List[BaseDetector] = []
        
        # Create GeofenceManager for door geofence
        from geofence.geofence_manager import GeofenceManager
        self.geofence_manager = GeofenceManager(frame_width, frame_height)
        
        # If geofence points are provided, set them up
        geofence_obj = None
        if door_geofence_points is not None:
            print(f"DEBUG: Setting up geofence with points: {door_geofence_points}")
            # Create geofence object directly
            geofence_obj = InteractivePolygonGeofence(None, frame_width, frame_height)
            geofence_obj.points = door_geofence_points
            self.geofence_manager.door_geofence = geofence_obj
            print(f"DEBUG: Created geofence object with {len(door_geofence_points)} points")
            
        print(f"DEBUG: GeofenceManager created, door_geofence: {self.geofence_manager.door_geofence}")
        
        # Tailgating detector - pass the GeofenceManager
        self.tailgating_detector = TailgatingDetector(
            config, 
            fps, 
            mode=mode,
            door_geofence=self.geofence_manager,  # Pass the GeofenceManager
            frame_width=frame_width, 
            frame_height=frame_height
        )
        self.detectors.append(self.tailgating_detector)
        
        # Loitering detector - now follows BaseDetector interface
        self.loitering_detector = LoiteringDetector(config, fps)
        self.detectors.append(self.loitering_detector)
        
        # Clustering detector
        self.clustering_detector = ClusteringDetector(config, fps, frame_width, frame_height)
        self.detectors.append(self.clustering_detector)
        
        # Sudden movement detector
        self.sudden_movement_detector = SuddenMovementDetector(config, fps)
        self.detectors.append(self.sudden_movement_detector)
        
        # Alert management
        self.active_alerts = []
    
    def analyze(self, tracked_objects: List[Dict]) -> List[Dict[str, Any]]:
        """
        Analyze tracked objects using all detectors
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of event dictionaries for backward compatibility
        """
        self.frame_count += 1
        all_events = []
        
        # Run all detectors that follow DetectionEvent interface
        for detector in self.detectors:
            detector_events = detector.analyze(tracked_objects)
            all_events.extend(detector_events)
        
        # Convert all events to legacy format for backward compatibility
        legacy_events = []
        
        for event in all_events:
            if hasattr(event, 'event_type'):  # DetectionEvent object
                legacy_event = {
                    "type": event.event_type,
                    "confidence": event.confidence,
                    "description": event.description,
                    "ts": event.timestamp if event.timestamp else time.time()
                }
                
                # Handle track_ids vs track_id for backward compatibility
                if len(event.track_ids) == 1:
                    legacy_event["track_id"] = event.track_ids[0]
                else:
                    legacy_event["track_ids"] = event.track_ids
                
                # Add metadata if present
                if event.metadata:
                    legacy_event.update(event.metadata)
                
                legacy_events.append(legacy_event)
        
        return legacy_events
    
    def get_geofence_status(self) -> Dict[str, Any]:
        """Get geofence status from tailgating detector"""
        return self.tailgating_detector.get_status()
    
    def get_door_geofence_visualization(self, frame):
        """Draw geofence visualization on frame"""
        return self.tailgating_detector.draw_geofence(frame)
    
    def set_door_geofence_points(self, points: List[tuple]):
        """Set door geofence points"""
        # Create geofence object if it doesn't exist
        if self.geofence_manager.door_geofence is None:
            print("DEBUG: Creating new geofence object")
            geofence_obj = InteractivePolygonGeofence(None, self.geofence_manager.frame_width, self.geofence_manager.frame_height)
            self.geofence_manager.door_geofence = geofence_obj
        
        # Set the points
        self.geofence_manager.door_geofence.points = points
        
        # Update the TailgatingDetector's reference
        self.tailgating_detector.door_geofence = self.geofence_manager.door_geofence
        print(f"DEBUG: Geofence points set, detector now has: {self.tailgating_detector.door_geofence}")
        print(f"DEBUG: Points in detector: {self.tailgating_detector.door_geofence.points if self.tailgating_detector.door_geofence else 'None'}")
    
    def setup_door_geofence_interactively(self, video_source=None):
        """Setup door geofence interactively"""
        success = self.geofence_manager.setup_interactive_geofence(video_source)
        if success:
            # Update TailgatingDetector's reference
            self.tailgating_detector.door_geofence = self.geofence_manager.door_geofence
            print("DEBUG: Interactive geofence setup complete, detector updated")
        return success
    
    # Status methods for individual detectors
    def get_loitering_status(self) -> Dict:
        """Get detailed status from loitering detector"""
        return self.loitering_detector.get_status()
    
    def get_sudden_movement_status(self) -> Dict:
        """Get status of the sudden movement detector"""
        if hasattr(self.sudden_movement_detector, 'get_status'):
            return self.sudden_movement_detector.get_status()
        return {}
    
    def get_comprehensive_status(self) -> Dict[str, Any]:
        """Get comprehensive status from all detectors"""
        status = {
            'frame_count': self.frame_count,
            'geofence': self.get_geofence_status(),
            'loitering': self.get_loitering_status(),
            'sudden_movement': self.get_sudden_movement_status()
        }
        
        # Add clustering status if available
        if hasattr(self.clustering_detector, 'get_status'):
            status['clustering'] = self.clustering_detector.get_status()
        
        return status
    
    def reset_all_detectors(self):
        """Reset all detector states"""
        # Reset all detectors
        for detector in self.detectors:
            detector.reset()
        
        # Clear tracking data
        self.frame_count = 0
    
    def reset_active_alerts(self):
        self.active_alerts.clear()
    
    def add_active_alert(self, alert):
        self.active_alerts.append(alert)
    
    def filter_active_alerts(self, current_ids: Iterable[int]):
        self.active_alerts = [alert for alert in self.active_alerts 
                              if any(tid in current_ids for tid in alert[1])]


# Enhanced configuration functions with improved loitering settings
def get_geofence_assume_first_config():
    """Configuration optimized for geofence-based assume_first_authorized mode with enhanced loitering"""
    return {
        'tailgating': {
            'distance_threshold': 120.0,
            'time_threshold': 2.0,
            'following_distance': 150.0,
            'group_formation_time': 4.0,
            'suspicious_gap': 1.5,
            'authorized_timeout': 6.0,
            'door_open_timeout': 10.0,
            'door_alert_interval': 10.0,
            'time_window_sec': 5.0
        },
        'clustering': {
            'group_size': 5,
            'radius_px': 100,
            'duration_sec': 2.0,
            'time_threshold': 120.0
        },
        'loiter': {
            # Basic loitering parameters
            'time_seconds': 10,
            'spatial_spread_px': 50,
            'movement_threshold_px': 30,
            'alert_interval_sec': 30,
        },
        'sudden_movement': {
            # Improved sudden movement settings
            'vel_threshold_px_per_sec': 150,        # Speed threshold for "fast" movement
            'acceleration_threshold': 200,           # Acceleration threshold (px/s²)
            'direction_change_threshold': 120,       # Degrees for sharp turns
            'min_movement_distance': 20,            # Minimum pixels to consider movement
            'min_speed_for_direction': 30,          # Minimum speed to calculate direction
            'sudden_acceleration_factor': 3.0,       # 3x speed increase = sudden
            'sudden_deceleration_factor': 0.3,      # 70% speed drop = sudden stop
            'erratic_direction_changes': 3,         # Changes in time window for erratic
            'erratic_time_window': 5.0              # Time window for erratic detection
        }
    }


def get_geofence_pure_proximity_config():
    """Configuration optimized for geofence-based pure_proximity mode with enhanced loitering"""
    return {
        'tailgating': {
            'distance_threshold': 100.0,
            'time_threshold': 1.5,
            'following_distance': 120.0,
            'group_formation_time': 3.0,
            'suspicious_gap': 1.0,
            'door_open_timeout': 8.0,
            'door_alert_interval': 10.0,
            'time_window_sec': 4.0
        },
        'clustering': {
            'group_size': 2,
            'radius_px': 80,
            'duration_sec': 2.0,
            'time_threshold': 120.0
        },
        'loiter': {
            # More sensitive for close proximity scenarios
            'time_seconds': 8,                      # Shorter threshold
            'spatial_spread_px': 40,                # Tighter containment
            'movement_threshold_px': 25,
            'alert_interval_sec': 25,
        },
        'sudden_movement': {
            # More sensitive settings for close proximity scenarios
            'vel_threshold_px_per_sec': 120,        # Lower threshold
            'acceleration_threshold': 180,
            'direction_change_threshold': 100,       # More sensitive for close quarters
            'min_movement_distance': 15,
            'min_speed_for_direction': 25,
            'sudden_acceleration_factor': 2.5,       # More sensitive
            'sudden_deceleration_factor': 0.4,
            'erratic_direction_changes': 3,
            'erratic_time_window': 4.0              # Shorter window
        }
    }


def get_high_security_config():
    """Configuration for high-security environments with aggressive detection"""
    return {
        'tailgating': {
            'distance_threshold': 80.0,             # Very close proximity
            'time_threshold': 1.0,                  # Quick detection
            'following_distance': 100.0,
            'group_formation_time': 2.0,
            'suspicious_gap': 0.8,
            'authorized_timeout': 4.0,
            'door_open_timeout': 6.0,
            'door_alert_interval': 5.0,
            'time_window_sec': 3.0
        },
        'clustering': {
            'group_size': 2,
            'radius_px': 60,
            'duration_sec': 1.5,
            'time_threshold': 60.0
        },
        'loiter': {
            # Aggressive loitering detection
            'time_seconds': 5,                      # Very short threshold
            'spatial_spread_px': 30,                # Very tight containment
            'movement_threshold_px': 20,
            'alert_interval_sec': 15,
        },
        'sudden_movement': {
            # Very sensitive sudden movement detection
            'vel_threshold_px_per_sec': 100,
            'acceleration_threshold': 150,
            'direction_change_threshold': 80,
            'min_movement_distance': 12,
            'min_speed_for_direction': 20,
            'sudden_acceleration_factor': 2.0,
            'sudden_deceleration_factor': 0.5,
            'erratic_direction_changes': 2,
            'erratic_time_window': 3.0
        }
    }


# Example usage
if __name__ == "__main__":
    # Create behavior manager with refactored loitering detection
    cfg = get_geofence_assume_first_config()
    behavior_manager = BehaviorManager(
        cfg, 
        fps=30, 
        mode="assume_first_authorized",
        frame_width=640, 
        frame_height=480
    )
    
    print("Refactored BehaviorManager initialized:")
    print(f"- {len(behavior_manager.detectors)} detectors loaded (all following BaseDetector interface)")
    print("- LoiteringDetector now integrated into standard detector pipeline")
    print("- Simplified architecture with consistent event handling")
    print("- All detectors produce DetectionEvent objects")
    
    # Show loitering configuration
    loiter_config = cfg['loiter']
    print(f"\nLoitering Settings:")
    print(f"- Time threshold: {loiter_config['time_seconds']}s")
    print(f"- Spatial spread: {loiter_config['spatial_spread_px']}px")
    print(f"- Alert interval: {loiter_config['alert_interval_sec']}s")