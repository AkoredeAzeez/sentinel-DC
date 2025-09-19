"""
Tailgating detection with geofence-based door monitoring.
"""
from typing import List, Dict, Set, Tuple, Optional
from collections import deque, defaultdict
from dataclasses import dataclass

from .base_detector import BaseDetector, DetectionEvent, EventType
from .geofence_manager import GeofenceManager
from utils import now_ts, dump_event

import numpy as np

@dataclass
class TailgateDetection:
    """Enhanced detection result for tailgating"""
    is_tailgating: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str


class DoorStateManager:
    """Manages door state for tailgating detection"""
    
    def __init__(self):
        self.door_was_closed = True
        self.authorized_id: Optional[int] = None
        self.unauthorized_ids: Set[int] = set()
        self.last_door_closed_frame = 0
        self.people_in_door_geofence: Set[int] = set()
        
    def reset_door_state(self, current_frame: int):
        """Reset door state when door closes"""
        self.door_was_closed = True
        self.authorized_id = None
        self.unauthorized_ids = set()
        self.last_door_closed_frame = current_frame
        
    def update_door_state(self, current_frame: int):
        """Update door state based on geofence occupancy"""
        if not self.people_in_door_geofence:
            if not self.door_was_closed:
                self.reset_door_state(current_frame)
        else:
            self.door_was_closed = False


class TailgatingDetector(BaseDetector):
    """Specialized detector for tailgating behavior"""
    
    def __init__(self, config: Dict, fps: float, mode: str = "assume_first_authorized",
                 video_source=None, door_geofence_points=None, 
                 frame_width: int = 640, frame_height: int = 480):
        """
        Initialize tailgating detector
        
        Args:
            config: Configuration dictionary
            fps: Frames per second
            mode: Detection mode ("assume_first_authorized" or "pure_proximity")
            video_source: Video source for interactive geofence creation
            door_geofence_points: Pre-defined door geofence points
            frame_width: Frame width for geofence
            frame_height: Frame height for geofence
        """
        super().__init__(config, fps)
        self.mode = mode
        
        # Initialize geofence manager
        self.geofence_manager = GeofenceManager(frame_width, frame_height)
        
        # Setup geofence
        if door_geofence_points:
            self.geofence_manager.set_geofence_points(door_geofence_points)
        elif video_source:
            self.geofence_manager.setup_interactive_geofence(video_source)
        
        # Initialize door state manager
        self.door_state = DoorStateManager()
        
        # Person tracking
        self.tailgate_persons: Dict[int, Dict] = {}
        self.people_geofence_history = defaultdict(list)
        
        # Detection parameters
        tailgate_config = config.get('tailgating', {})
        self.distance_threshold = tailgate_config.get('distance_threshold', 120.0)
        self.time_threshold = tailgate_config.get('time_threshold', 2.0)
        self.following_distance_threshold = tailgate_config.get('following_distance', 150.0)
        self.group_formation_time = tailgate_config.get('group_formation_time', 3.0)
        self.suspicious_gap_threshold = tailgate_config.get('suspicious_gap', 1.0)
        self.door_open_timeout = tailgate_config.get('door_open_timeout', 8.0)
        self.door_alert_interval = tailgate_config.get('door_alert_interval', 10.0)
        
        # Convert time thresholds to frames
        self.time_threshold_frames = self.seconds_to_frames(self.time_threshold)
        self.group_formation_time_frames = self.seconds_to_frames(self.group_formation_time)
        self.door_open_timeout_frames = self.seconds_to_frames(self.door_open_timeout)
        self.door_alert_interval_frames = self.seconds_to_frames(self.door_alert_interval)
        
        # Door open tracking
        self.door_open_since_frame: Optional[int] = None
        self.last_door_alert_frame: Optional[int] = None
        
        # Track flagged suspicious entries
        self.flagged_suspicious_entries: Set[int] = set()
        
        # Fallback Y-threshold for when no geofence is defined
        self.door_threshold_y = tailgate_config.get('door_threshold_y', 300)
    
    def update_tracks(self, tracked_objs: List[Dict]):
        """Update person tracking data"""
        self.update_frame_count()
        
        for obj in tracked_objs:
            track_id = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self._update_person_data(track_id, cx, cy, tlbr)
        
        # Update door state
        self.door_state.update_door_state(self.frame_count)
    
    def _update_person_data(self, track_id: int, cx: int, cy: int, tlbr: Tuple):
        """Update individual person tracking data"""
        # Check if person is in door geofence
        if self.geofence_manager.is_geofence_defined():
            overlap_percent = self.geofence_manager.check_bbox_geofence_overlap(tlbr)
            is_in_door_zone = overlap_percent >= 0.75
        else:
            # Fallback to Y-threshold
            is_in_door_zone = cy > self.door_threshold_y
        
        if track_id not in self.tailgate_persons:
            self.tailgate_persons[track_id] = {
                'first_seen_frame': self.frame_count,
                'last_seen_frame': self.frame_count,
                'center_history': [(cx, cy, self.frame_count)],
                'crossed_threshold': False,
                'entry_authorized': False,
                'is_entering': False,
                'velocity': (0.0, 0.0),
                'bbox': tlbr,
                'entry_order_frame': None,
                'in_door_geofence': is_in_door_zone,
                'geofence_entry_frame': self.frame_count if is_in_door_zone else None
            }
        else:
            person = self.tailgate_persons[track_id]
            person['last_seen_frame'] = self.frame_count
            person['center_history'].append((cx, cy, self.frame_count))
            
            # Keep limited history
            if len(person['center_history']) > 10:
                person['center_history'].pop(0)
            
            # Calculate velocity
            if len(person['center_history']) >= 2:
                prev_x, prev_y, prev_frame = person['center_history'][-2]
                frame_diff = max(1, self.frame_count - prev_frame)
                person['velocity'] = ((cx - prev_x) / frame_diff, (cy - prev_y) / frame_diff)
            
            # Handle geofence entry/exit
            was_in_geofence = person['in_door_geofence']
            person['in_door_geofence'] = is_in_door_zone
            
            # Check for geofence entry
            if not was_in_geofence and is_in_door_zone:
                person['geofence_entry_frame'] = self.frame_count
                person['crossed_threshold'] = True
                person['entry_order_frame'] = self.frame_count
                person['is_entering'] = abs(person['velocity'][0]) > abs(person['velocity'][1]) or person['velocity'][1] > 0
                
            person['bbox'] = tlbr
        
        # Update global door geofence tracking
        if is_in_door_zone:
            self.door_state.people_in_door_geofence.add(track_id)
        else:
            self.door_state.people_in_door_geofence.discard(track_id)
    
    def _detect_door_held_open(self) -> List[TailgateDetection]:
        """Detect when door is held open too long"""
        detections = []
        people_in_door = list(self.door_state.people_in_door_geofence)
        
        if len(people_in_door) > 0:
            if self.door_open_since_frame is None:
                self.door_open_since_frame = self.frame_count
                self.last_door_alert_frame = None
            
            # Check if door has been open too long
            door_open_duration_frames = self.frame_count - self.door_open_since_frame
            
            if door_open_duration_frames >= self.door_open_timeout_frames:
                should_alert = (self.last_door_alert_frame is None or 
                              (self.frame_count - self.last_door_alert_frame) >= self.door_alert_interval_frames)
                
                if should_alert:
                    door_open_duration_seconds = self.frames_to_seconds(door_open_duration_frames)
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.7,
                        event_type="door_held_open",
                        track_ids=people_in_door,
                        description=f"Door geofence occupied for {door_open_duration_seconds:.1f} seconds"
                    ))
                    self.last_door_alert_frame = self.frame_count
        else:
            # Door is clear
            self.door_open_since_frame = None
            self.last_door_alert_frame = None
        
        return detections
    
    def _detect_assume_first_authorized(self) -> List[TailgateDetection]:
        """Detection logic for assume_first_authorized mode"""
        detections = []
        current_ids_with_overlap = {}
        
        # Get IDs significantly inside geofence
        for tid in self.door_state.people_in_door_geofence:
            if tid in self.tailgate_persons:
                person = self.tailgate_persons[tid]
                if 'bbox' in person:
                    if self.geofence_manager.is_geofence_defined():
                        overlap = self.geofence_manager.check_bbox_geofence_overlap(person['bbox'])
                        if overlap >= 0.75:
                            current_ids_with_overlap[tid] = overlap
                    else:
                        current_ids_with_overlap[tid] = 1.0
        
        # Initialize door state if needed
        if not hasattr(self.door_state, 'door_was_closed'):
            self.door_state.reset_door_state(self.frame_count)
        
        # Check for new entries
        for tid, overlap in current_ids_with_overlap.items():
            if self.door_state.authorized_id is None:
                # First entry after door closed
                self.door_state.authorized_id = tid
                detections.append(TailgateDetection(
                    is_tailgating=False,
                    confidence=0.9,
                    event_type="valid_entry",
                    track_ids=[tid],
                    description="Authorized entry after door closed"
                ))
            elif tid != self.door_state.authorized_id and tid not in self.door_state.unauthorized_ids:
                # Additional entry before door closed
                if overlap >= 0.75:
                    self.door_state.unauthorized_ids.add(tid)
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.95,
                        event_type="tailgating",
                        track_ids=[tid],
                        description=f"Tailgating: ID {tid} entered while door open (authorized: {self.door_state.authorized_id})"
                    ))
        
        # Check for suspicious entries (appeared inside without crossing)
        for tid in self.door_state.people_in_door_geofence:
            person = self.tailgate_persons.get(tid)
            if (tid not in self.flagged_suspicious_entries and 
                person and person.get('geofence_entry_frame') == person.get('first_seen_frame')):
                self.flagged_suspicious_entries.add(tid)
                detections.append(TailgateDetection(
                    is_tailgating=True,
                    confidence=1.0,
                    event_type="suspicious_entry",
                    track_ids=[tid],
                    description=f"Suspicious entry: ID {tid} appeared inside geofence without crossing"
                ))
        
        return detections
    
    def _detect_pure_proximity(self) -> List[TailgateDetection]:
        """Detection logic for pure_proximity mode"""
        detections = []
        
        # Get recent geofence entrants
        recent_entrants = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if (person.get('geofence_entry_frame') and 
                self.frame_count - person['geofence_entry_frame'] < self.group_formation_time_frames)
        ]
        
        if len(recent_entrants) < 2:
            return detections
        
        # Check for tight groupings
        people_positions = {}
        for tid, person in recent_entrants:
            if person['center_history']:
                people_positions[tid] = person['center_history'][-1][:2]
        
        # Find clusters
        processed = set()
        tight_groups = []
        
        for tid in people_positions:
            if tid in processed:
                continue
            
            cluster = [tid]
            pos = people_positions[tid]
            
            for other_tid in people_positions:
                if other_tid != tid and other_tid not in processed:
                    other_pos = people_positions[other_tid]
                    distance = self.calculate_distance(pos, other_pos)
                    
                    if distance < self.distance_threshold:
                        cluster.append(other_tid)
            
            if len(cluster) > 1:
                tight_groups.append(cluster)
                processed.update(cluster)
        
        # Generate detections
        for group in tight_groups:
            if len(group) >= 3:
                detections.append(TailgateDetection(
                    is_tailgating=True,
                    confidence=0.7,
                    event_type="group_tailgating",
                    track_ids=group,
                    description=f"Suspicious geofence group entry: {len(group)} people in tight formation"
                ))
            elif len(group) == 2:
                tid1, tid2 = group
                person1 = self.tailgate_persons[tid1]
                person2 = self.tailgate_persons[tid2]
                
                frame1 = person1.get('geofence_entry_frame', 0)
                frame2 = person2.get('geofence_entry_frame', 0)
                time_gap_frames = abs(frame1 - frame2)
                time_gap_seconds = self.frames_to_seconds(time_gap_frames)
                
                if time_gap_seconds < self.suspicious_gap_threshold:
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.6,
                        event_type="suspicious_following",
                        track_ids=group,
                        description=f"Suspicious geofence following: {time_gap_seconds:.1f}s gap"
                    ))
        
        return detections
    
    def _cleanup_old_data(self):
        """Clean up old tracking data"""
        cleanup_frame_threshold = 15.0 * self.fps
        self.tailgate_persons = {
            tid: person for tid, person in self.tailgate_persons.items()
            if self.frame_count - person['last_seen_frame'] < cleanup_frame_threshold
        }
        
        # Clean up door geofence tracking
        self.door_state.people_in_door_geofence = {
            tid for tid in self.door_state.people_in_door_geofence 
            if tid in self.tailgate_persons
        }
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """Main analysis method"""
        self.update_tracks(tracked_objects)
        
        # Detect door held open
        door_detections = self._detect_door_held_open()
        
        # Mode-specific detection
        if self.mode == "assume_first_authorized":
            mode_detections = self._detect_assume_first_authorized()
        else:  # pure_proximity
            mode_detections = self._detect_pure_proximity()
        
        # Combine all detections
        all_detections = door_detections + mode_detections
        
        # Clean up old data
        self._cleanup_old_data()
        
        # Convert to standard events
        events = []
        for detection in all_detections:
            if detection.is_tailgating or self.mode == "assume_first_authorized":
                event = DetectionEvent(
                    event_type=detection.event_type,
                    confidence=detection.confidence,
                    track_ids=detection.track_ids,
                    description=detection.description,
                    timestamp=now_ts()
                )
                events.append(event)
                
                # Dump event for logging
                ev = {
                    "type": detection.event_type,
                    "track_ids" if len(detection.track_ids) > 1 else "track_id": 
                        detection.track_ids if len(detection.track_ids) > 1 else detection.track_ids[0] if detection.track_ids else None,
                    "confidence": detection.confidence,
                    "description": detection.description,
                    "ts": now_ts()
                }
                dump_event(ev)
        
        return events
    
    def get_geofence_status(self) -> Dict:
        """Get current status of geofence and door state"""
        return {
            'people_in_door_geofence': list(self.door_state.people_in_door_geofence),
            'door_open_since_frame': self.door_open_since_frame,
            'door_open_duration_seconds': (
                self.frames_to_seconds(self.frame_count - self.door_open_since_frame) 
                if self.door_open_since_frame else 0
            ),
            'geofence_defined': self.geofence_manager.is_geofence_defined(),
            'total_tracked_people': len(self.tailgate_persons),
            'authorized_id': self.door_state.authorized_id,
            'unauthorized_count': len(self.door_state.unauthorized_ids)
        }
    
    def draw_geofence(self, frame) -> np.ndarray:
        """Draw geofence visualization on frame"""
        return self.geofence_manager.draw_geofence(frame)