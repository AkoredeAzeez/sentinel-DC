"""
Refactored Behavior Manager - orchestrates multiple specialized detectors.
Updated to use refactored LoiteringDetector that follows BaseDetector interface.
"""
import time
from typing import Iterable, List, Dict, Any
from detectors.base_detector import TrackedObject
from detectors import (
    BaseDetector, 
    TailgatingDetector, 
    ClusteringDetector,
    ###LoiteringDetector,
    LoiteringDetector,
    ###SuddenMovementDetectory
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

        self.loitering_detector = LoiteringDetector(config, self.timer)
        self.detectors.append(self.loitering_detector)
        
        # Clustering detector
        self.clustering_detector = ClusteringDetector(config, self.timer, frame_width, frame_height)
        self.detectors.append(self.clustering_detector)
        
        # Sudden movement detector
        # self.sudden_movement_detector = SuddenMovementDetector(config, self.timer)
        # self.detectors.append(self.sudden_movement_detector)
        
        self.sudden_movement_detector = SuddenMovementDetector(config, self.timer)
        self.detectors.append(self.sudden_movement_detector)
        # NEW: Pose-based detector (if enabled in config)
        if config.get('pose', {}).get('enable', False):
                # Try the common module names for backward compatibility
                imported = False
                for module_name in ('detectors.pose_detector', 'detectors.pose_analysis_detector'):
                    try:
                        module = __import__(module_name, fromlist=['PoseAnalysisDetector'])
                        PoseAnalysisDetector = getattr(module, 'PoseAnalysisDetector')
                        self.pose_detector = PoseAnalysisDetector(config, self.timer)
                        self.detectors.append(self.pose_detector)
                        print(f"✓ PoseAnalysisDetector initialized from {module_name}")
                        imported = True
                        break
                    except ImportError:
                        # Try next candidate
                        continue
                    except Exception as e:
                        print(f"⚠️  Failed to initialize PoseAnalysisDetector from {module_name}: {e}")
                        imported = True
                        self.pose_detector = None
                        break

                if not imported:
                    print("⚠️  PoseAnalysisDetector not found (tried detectors.pose_detector and detectors.pose_analysis_detector)")
                    self.pose_detector = None
        else:
            self.pose_detector = None
        # Alert management
        # active_alerts holds dicts: { 'msg': str, 'track_ids': list, 'first_frame': int }
        self.active_alerts = []
        # How long (seconds) to keep non-tailgating alerts after tracks disappear. 0 = remove immediately
        self.alert_persistence_seconds = self.config.get('alert_persistence_seconds', 0)
        # Tailgating-specific persistence (seconds). Keep tailgating alerts for this long after related tracks disappear.
        self.tailgating_alert_persistence_seconds = self.config.get('tailgating_alert_persistence_seconds', 10)
        # Cooldown to avoid re-adding identical alerts too frequently (seconds)
        self.alert_cooldown_seconds = self.config.get('alert_cooldown_seconds', 3)
        # last emission timestamps keyed by (event_type, tuple(track_ids)) or ('msg', msg)
        self._last_alert_ts = {}
        # self.detectors = [self.sudden_movement_detector]
    
    def analyze(self, tracked_objects: List[TrackedObject]) -> List[Dict[str, Any]]:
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
    
    def get_comprehensive_status(self) -> Dict[str, Any]:
        """Get comprehensive status from all detectors"""
        status = {
            'frame_count': self.timer.frame,
            'geofence': self.get_geofence_status(),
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
    
    def add_active_alert(self, alert, event_type: str = None):
        """
        Add an active alert.

        alert may be:
          - (msg, track_ids)
          - { 'msg': ..., 'track_ids': [...] }

        event_type may be provided (e.g., 'tailgating', 'group_tailgating', etc.)
        """
        # Accept either tuple(msg, track_ids) or dict form
        if isinstance(alert, (tuple, list)):
            msg, track_ids = alert
        elif isinstance(alert, dict):
            msg = alert.get('msg')
            track_ids = alert.get('track_ids', [])
        else:
            # Unknown format - ignore
            return

        # Build a canonical key: prefer (event_type, sorted track_ids) for specificity
        if track_ids:
            try:
                canonical_key = (event_type or 'generic', tuple(sorted(int(t) for t in track_ids)))
            except Exception:
                canonical_key = (event_type or 'generic', tuple(track_ids))
        else:
            # Fallback to message-level key
            canonical_key = ('msg', msg)

        # If there is already an active alert with the same canonical key, don't add duplicate
        for a in self.active_alerts:
            a_track_ids = a.get('track_ids', [])
            a_type = a.get('type')
            if a_track_ids:
                try:
                    a_key = (a_type or 'generic', tuple(sorted(int(t) for t in a_track_ids)))
                except Exception:
                    a_key = (a_type or 'generic', tuple(a_track_ids))
            else:
                a_key = ('msg', a.get('msg'))

            if a_key == canonical_key:
                # Update timestamp so cooldown is respected and don't re-add
                now = time.time()
                self._last_alert_ts[canonical_key] = now
                return False

        now = time.time()
        last = self._last_alert_ts.get(canonical_key)
        if last is not None and (now - last) < self.alert_cooldown_seconds:
            # Too soon to re-emit same alert
            return False

        # Avoid duplicate messages in active list (exact same msg)
        for a in self.active_alerts:
            if a.get('msg') == msg:
                # Update timestamp so cooldown is respected and don't re-add
                self._last_alert_ts[canonical_key] = now
                return False

        # Add the alert and record timestamp
        self.active_alerts.append({
            'msg': msg,
            'track_ids': list(track_ids) if track_ids is not None else [],
            'first_frame': getattr(self, 'timer').frame if hasattr(self, 'timer') else 0,
            'type': event_type
        })
        self._last_alert_ts[canonical_key] = now
        return True
    
    def filter_active_alerts(self, current_ids: Iterable[int]):
        max_frames = self.timer.seconds_to_frames(self.alert_persistence_seconds)
        filtered = []
        for alert in self.active_alerts:
            # If any of the alert's track ids are still present, keep it
            if any(tid in current_ids for tid in alert.get('track_ids', [])):
                filtered.append(alert)
                continue

            # Tailgating alerts: keep for tailgating_alert_persistence_seconds even after tracks leave
            if alert.get('type') in ('tailgating', 'group_tailgating', 'suspicious_entry'):
                tail_max_frames = self.timer.seconds_to_frames(self.tailgating_alert_persistence_seconds)
                age = self.timer.frame - alert.get('first_frame', 0)
                if age < tail_max_frames:
                    filtered.append(alert)
                # else drop it
                continue

            # For other alerts, only keep if within the generic persistence window
            age = self.timer.frame - alert.get('first_frame', 0)
            if age < max_frames:
                filtered.append(alert)

        self.active_alerts = filtered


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
