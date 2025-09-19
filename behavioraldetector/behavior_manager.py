"""
Refactored Behavior Manager - orchestrates multiple specialized detectors.
"""
from typing import List, Dict, Any
from detectors import (
    BaseDetector, 
    TailgatingDetector, 
    LoiteringDetector,
    ClusteringDetector, 
    SuddenMovementDetector
)
from detectors.base_detector import DetectionEvent


class BehaviorManager:
    """
    Orchestrates multiple behavior detectors for comprehensive analysis.
    
    This refactored version follows the Single Responsibility Principle by
    delegating specific detection tasks to specialized detector classes.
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
        
        # Initialize specialized detectors
        self.detectors: List[BaseDetector] = []
        
        # Tailgating detector (most complex)
        self.tailgating_detector = TailgatingDetector(
            config, fps, mode, video_source, 
            door_geofence_points, frame_width, frame_height
        )
        self.detectors.append(self.tailgating_detector)
        
        # Other behavior detectors
        self.loitering_detector = LoiteringDetector(config, fps)
        self.detectors.append(self.loitering_detector)
        
        self.clustering_detector = ClusteringDetector(config, fps)
        self.detectors.append(self.clustering_detector)
        
        self.sudden_movement_detector = SuddenMovementDetector(config, fps)
        self.detectors.append(self.sudden_movement_detector)
    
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
        
        # Run each detector
        for detector in self.detectors:
            detector_events = detector.analyze(tracked_objects)
            all_events.extend(detector_events)
        
        # Convert DetectionEvent objects to dictionaries for backward compatibility
        legacy_events = []
        for event in all_events:
            legacy_event = {
                "type": event.event_type,
                "confidence": event.confidence,
                "description": event.description,
                "ts": event.timestamp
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
        return self.tailgating_detector.get_geofence_status()
    
    def get_door_geofence_visualization(self, frame):
        """Draw geofence visualization on frame"""
        return self.tailgating_detector.draw_geofence(frame)
    
    def set_door_geofence_points(self, points: List[tuple]):
        """Set door geofence points"""
        self.tailgating_detector.geofence_manager.set_geofence_points(points)
    
    def setup_door_geofence_interactively(self, video_source=None):
        """Setup door geofence interactively"""
        return self.tailgating_detector.geofence_manager.setup_interactive_geofence(video_source)
    
    # Legacy compatibility methods
    def register_entry_line(self, tid):
        """Legacy method for backward compatibility"""
        # This could delegate to tailgating detector if needed
        return False, []
    
    def update_tracks(self, tracked_objs):
        """Legacy method - now handled by individual detectors"""
        pass


# Configuration functions for backward compatibility
def get_geofence_assume_first_config():
    """Configuration optimized for geofence-based assume_first_authorized mode"""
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
            'group_size': 2,
            'radius_px': 100,
            'duration_sec': 3.0,
            'time_threshold': 120.0
        },
        'loiter': {'time_seconds': 10, 'spatial_spread_px': 50},
        'sudden_movement': {'vel_threshold_px_per_sec': 200}
    }


def get_geofence_pure_proximity_config():
    """Configuration optimized for geofence-based pure_proximity mode"""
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
        'loiter': {'time_seconds': 10, 'spatial_spread_px': 50},
        'sudden_movement': {'vel_threshold_px_per_sec': 200}
    }


# Example usage
if __name__ == "__main__":
    # Create behavior manager with refactored architecture
    cfg = get_geofence_assume_first_config()
    behavior_manager = BehaviorManager(
        cfg, 
        fps=30, 
        mode="assume_first_authorized",
        frame_width=640, 
        frame_height=480
    )
    
    print("Refactored BehaviorManager initialized with specialized detectors:")
    print(f"- {len(behavior_manager.detectors)} detectors loaded")
    print("- Tailgating detection with geofence support")
    print("- Loitering detection")
    print("- Clustering detection")
    print("- Sudden movement detection")