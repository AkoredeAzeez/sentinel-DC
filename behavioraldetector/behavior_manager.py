"""
Refactored Behavior Manager - orchestrates multiple specialized detectors.
Updated to use enhanced loitering detection with pattern analysis.
"""
from typing import List, Dict, Any
from collections import deque
import time
from detectors import (
    BaseDetector, 
    TailgatingDetector, 
    ClusteringDetector
    # Note: Removed basic LoiteringDetector import
)
from detectors.base_detector import DetectionEvent

# Import our enhanced detectors
from loitering_detector import LoiteringDetector, LoiteringDetection
from sudden_movement_detector import SuddenMovementDetector
from geofence.geofence1 import InteractivePolygonGeofence


class BehaviorManager:
    """
    Orchestrates multiple behavior detectors for comprehensive analysis.
    
    This refactored version follows the Single Responsibility Principle by
    delegating specific detection tasks to specialized detector classes.
    Updated with enhanced loitering detection that includes pattern analysis,
    irregular behavior detection, and zone monitoring.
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
        
        # Position tracking for detectors that need historical data
        self.position_tracker = {}
        
        # Initialize specialized detectors
        self.detectors: List[BaseDetector] = []
        
        # Create GeofenceManager for door geofence
        from detectors.geofence_manager import GeofenceManager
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
        
        # Enhanced loitering detector with pattern analysis
        self.loitering_detector = LoiteringDetector(config, fps)
        # Note: Enhanced loitering detector doesn't follow BaseDetector interface
        # so we don't add it to self.detectors list
        
        # Clustering detector
        self.clustering_detector = ClusteringDetector(config, fps, frame_width, frame_height)
        self.detectors.append(self.clustering_detector)
        
        # Improved sudden movement detector
        self.sudden_movement_detector = SuddenMovementDetector(config, fps)
    
    def _update_position_tracker(self, tracked_objects: List[Dict]):
        """Update position tracking for detectors that need historical data"""
        current_time = time.time()
        
        # Clear old tracks first
        current_track_ids = {obj.get('track_id') for obj in tracked_objects if obj.get('track_id') is not None}
        inactive_ids = set(self.position_tracker.keys()) - current_track_ids
        for tid in inactive_ids:
            del self.position_tracker[tid]
        
        # Update active tracks
        for obj in tracked_objects:
            track_id = obj.get('track_id')
            if track_id is None:
                continue
                
            # Get position (handle different possible keys)
            x, y = None, None
            if 'bbox' in obj:
                # Calculate center from bbox [x, y, w, h]
                bbox = obj['bbox']
                x = bbox[0] + bbox[2] / 2
                y = bbox[1] + bbox[3] / 2
            elif 'center' in obj:
                x, y = obj['center']
            elif 'position' in obj:
                x, y = obj['position']
            elif 'x' in obj and 'y' in obj:
                x, y = obj['x'], obj['y']
            
            if x is not None and y is not None:
                # Initialize deque for new tracks
                if track_id not in self.position_tracker:
                    self.position_tracker[track_id] = deque(maxlen=200)  # Increased for pattern analysis
                
                # Add position with timestamp
                self.position_tracker[track_id].append((x, y, current_time))
    
    def _convert_position_tracker_to_loitering_format(self) -> Dict[int, List]:
        """Convert position tracker format to what EnhancedLoiteringDetector expects"""
        loitering_positions = {}
        for track_id, positions in self.position_tracker.items():
            if len(positions) > 0:
                # Enhanced loitering detector expects list of (x, y, timestamp) tuples
                loitering_positions[track_id] = list(positions)
        return loitering_positions
    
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
        
        # Update position tracking for detectors that need historical data
        self._update_position_tracker(tracked_objects)
        
        # Run standard detectors that follow DetectionEvent interface
        for detector in self.detectors:
            detector_events = detector.analyze(tracked_objects)
            all_events.extend(detector_events)
        
        # Run enhanced loitering detector separately
        loitering_positions = self._convert_position_tracker_to_loitering_format()
        loitering_detections = self.loitering_detector.detect(loitering_positions)
        
        # Run improved sudden movement detector separately
        sudden_movement_detections = self.sudden_movement_detector.detect(self.position_tracker)
        
        # Convert all events to legacy format for backward compatibility
        legacy_events = []
        
        # Handle DetectionEvent objects from standard detectors
        for event in all_events:
            if hasattr(event, 'event_type'):  # DetectionEvent object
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
        
        # Handle LoiteringDetection objects from enhanced detector
        for detection in loitering_detections:
            legacy_event = {
                "type": detection.event_type,
                "confidence": detection.confidence,
                "description": detection.description,
                "ts": time.time()  # LoiteringDetection doesn't include timestamp
            }
            
            # Handle track_ids vs track_id for backward compatibility
            if len(detection.track_ids) == 1:
                legacy_event["track_id"] = detection.track_ids[0]
            else:
                legacy_event["track_ids"] = detection.track_ids
            
            # Add enhanced metadata from loitering detection
            if detection.metadata:
                # Include rich metadata from pattern analysis
                metadata_copy = detection.metadata.copy()
                
                # Convert some metadata for better readability
                if 'recent_patterns' in metadata_copy:
                    metadata_copy['pattern_history'] = ', '.join(metadata_copy['recent_patterns'][-3:])
                
                if 'detection_reasons' in metadata_copy:
                    metadata_copy['reasons'] = ', '.join(metadata_copy['detection_reasons'])
                
                legacy_event.update(metadata_copy)
            
            legacy_events.append(legacy_event)
        
        # Handle SuddenMovementDetection objects from improved detector
        for detection in sudden_movement_detections:
            legacy_event = {
                "type": detection.event_type,
                "confidence": detection.confidence,
                "description": detection.description,
                "ts": detection.metadata.get('timestamp') if detection.metadata else time.time()
            }
            
            # Handle track_ids vs track_id for backward compatibility
            if len(detection.track_ids) == 1:
                legacy_event["track_id"] = detection.track_ids[0]
            else:
                legacy_event["track_ids"] = detection.track_ids
            
            # Add metadata if present
            if detection.metadata:
                # Exclude timestamp from metadata since it's already in 'ts'
                metadata = {k: v for k, v in detection.metadata.items() if k != 'timestamp'}
                legacy_event.update(metadata)
            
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
        #print(f"DEBUG: BehaviorManager.set_door_geofence_points called with: {points}")
        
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
    
    # Enhanced status methods
    def get_loitering_status(self) -> Dict:
        """Get detailed status from enhanced loitering detector"""
        return self.loitering_detector.get_status()
    
    def get_sudden_movement_status(self) -> Dict:
        """Get status of the improved sudden movement detector"""
        return self.sudden_movement_detector.get_status()
    
    def get_comprehensive_status(self) -> Dict[str, Any]:
        """Get comprehensive status from all detectors"""
        status = {
            'frame_count': self.frame_count,
            'tracked_objects': len(self.position_tracker),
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
        # Reset standard detectors
        for detector in self.detectors:
            if hasattr(detector, 'reset'):
                detector.reset()
        
        # Reset enhanced detectors
        self.loitering_detector.reset()
        
        if hasattr(self.sudden_movement_detector, 'reset'):
            self.sudden_movement_detector.reset()
        
        # Clear position tracker
        self.position_tracker.clear()
        self.frame_count = 0
    
    # Legacy compatibility methods
    def register_entry_line(self, tid):
        """Legacy method for backward compatibility"""
        # This could delegate to tailgating detector if needed
        return False, []
    
    def update_tracks(self, tracked_objs):
        """Legacy method - now handled by individual detectors"""
        pass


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
            
            # Enhanced pattern analysis parameters
            'pattern_analysis_window': 50,
            'irregular_threshold': 0.4,
            'suspicious_threshold': 0.6,
            'multi_pattern_window': 100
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
            
            # Enhanced parameters for close quarters
            'pattern_analysis_window': 40,
            'irregular_threshold': 0.3,             # More sensitive
            'suspicious_threshold': 0.5,            # More sensitive
            'multi_pattern_window': 80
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
            
            # Enhanced parameters for maximum sensitivity
            'pattern_analysis_window': 30,
            'irregular_threshold': 0.25,            # Very sensitive
            'suspicious_threshold': 0.4,            # Very sensitive
            'multi_pattern_window': 60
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
    # Create behavior manager with enhanced loitering detection
    cfg = get_geofence_assume_first_config()
    behavior_manager = BehaviorManager(
        cfg, 
        fps=30, 
        mode="assume_first_authorized",
        frame_width=640, 
        frame_height=480
    )
    
    print("Enhanced BehaviorManager initialized with advanced pattern analysis:")
    print(f"- {len(behavior_manager.detectors)} standard detectors loaded")
    print("- Enhanced LoiteringDetector with:")
    print("  * Pattern analysis (pacing, circling, irregular movement)")
    print("  * Spatial entropy calculations")
    print("  * Zone-based behavior analysis")
    print("  * Multi-factor confidence scoring")
    print("  * Temporal irregularity detection")
    print("- Improved SuddenMovementDetector")
    print("- Tailgating detection with geofence support")
    print("- Clustering detection")
    
    # Show enhanced loitering configuration
    loiter_config = cfg['loiter']
    print(f"\nEnhanced Loitering Settings:")
    print(f"- Time threshold: {loiter_config['time_seconds']}s")
    print(f"- Spatial spread: {loiter_config['spatial_spread_px']}px")
    print(f"- Pattern window: {loiter_config['pattern_analysis_window']} positions")
    print(f"- Irregular threshold: {loiter_config['irregular_threshold']}")
    print(f"- Suspicious threshold: {loiter_config['suspicious_threshold']}")
    print(f"- Alert interval: {loiter_config['alert_interval_sec']}s")
    
    # Demonstrate status retrieval
    print(f"\nStatus methods available:")
    print("- get_comprehensive_status(): Complete system overview")
    print("- get_loitering_status(): Detailed loitering analysis")
    print("- get_sudden_movement_status(): Movement detection state")
    print("- get_geofence_status(): Tailgating/geofence information")