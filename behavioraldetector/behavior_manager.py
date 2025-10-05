"""
Refactored Behavior Manager - orchestrates multiple specialized detectors.
Updated to use refactored LoiteringDetector that follows BaseDetector interface.
"""
from typing import Iterable, List, Dict, Any
from detectors import (
    BaseDetector, 
    TailgatingDetector, 
    ClusteringDetector,
    ###LoiteringDetector,
    NewLoiteringDetector,
    SuddenMovementDetector
)
from detectors.timer import Timer
from geofence.interactive import InteractivePolygonGeofence


class BehaviorManager:
    """
    Orchestrates multiple behavior detectors for comprehensive analysis.
    
    This refactored version follows the Single Responsibility Principle by
    delegating specific detection tasks to specialized detector classes.
    All detectors now follow the BaseDetector interface for consistency.
    """
    
    def __init__(self, config: Dict[str, Any], fps: int, 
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
        self.timer = Timer(fps)
        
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
            self.timer,
            mode=mode,
            door_geofence=self.geofence_manager,  # Pass the GeofenceManager
            frame_width=frame_width, 
            frame_height=frame_height
        )
        self.detectors.append(self.tailgating_detector)
        
        # Loitering detector - now follows BaseDetector interface
        #self.loitering_detector = LoiteringDetector(config, self.timer)
        #self.detectors.append(self.loitering_detector)

        self.new_loitering_detector = NewLoiteringDetector(config, self.timer)
        self.detectors.append(self.new_loitering_detector)
        
        # Clustering detector
        self.clustering_detector = ClusteringDetector(config, self.timer, frame_width, frame_height)
        self.detectors.append(self.clustering_detector)
        
        # Sudden movement detector
        self.sudden_movement_detector = SuddenMovementDetector(config, self.timer)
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
        self.timer.tick()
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
                    "ts": event.timestamp if event.timestamp else self.timer.time()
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
            'frame_count': self.timer.frame,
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
        self.timer.reset()
    
    def reset_active_alerts(self):
        self.active_alerts.clear()
    
    def add_active_alert(self, alert):
        self.active_alerts.append(alert)
    
    def filter_active_alerts(self, current_ids: Iterable[int]):
        self.active_alerts = [alert for alert in self.active_alerts 
                              if any(tid in current_ids for tid in alert[1])]


# Configuration loader function
def load_behavior_cfg(config_name: str) -> Dict[str, Any]:
    """
    Load behavior detection configuration from YAML file.
    
    Args:
        config_name: Name of the configuration to load. Can be:
            - 'geofence_assume_first' - Balanced detection for assume_first_authorized mode
            - 'geofence_pure_proximity' - Sensitive detection for close proximity scenarios  
            - 'high_security' - Aggressive detection for high-security environments
            - Custom filename (with or without .yaml extension)
    
    Returns:
        Dictionary containing configuration parameters for all detectors
        
    Raises:
        FileNotFoundError: If configuration file doesn't exist
        yaml.YAMLError: If YAML file is malformed
    """
    import yaml
    import os
    
    # Determine the config file path
    config_file = config_name if config_name.endswith('.yaml') else f"{config_name}_config.yaml"
    
    # Look for config file in current directory first, then same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        config_file,  # Current working directory
        os.path.join(script_dir, config_file),  # Same directory as behavior_manager.py
    ]
    
    config_path = None
    for path in possible_paths:
        if os.path.exists(path):
            config_path = path
            break
    
    if not config_path:
        raise FileNotFoundError(f"Configuration file not found: {config_file}. "
                              f"Searched in: {', '.join(possible_paths)}")
    
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
            
        # Validate that required sections exist
        required_sections = ['tailgating', 'clustering', 'loiter', 'sudden_movement']
        missing_sections = [section for section in required_sections if section not in config]
        
        if missing_sections:
            raise ValueError(f"Configuration file missing required sections: {missing_sections}")
            
        return config
        
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML configuration file {config_path}: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading configuration from {config_path}: {e}")
