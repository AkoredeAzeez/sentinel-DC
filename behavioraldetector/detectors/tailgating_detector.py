"""
Tailgating Detection Module - Modified to follow BaseDetector interface
Handles all tailgating-related detection logic using geofence-based approach
"""

import numpy as np
import time
from collections import defaultdict, deque
from typing import List, Dict, Optional, Tuple, cast

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from geofence.geofence_manager import GeofenceManager
from geofence.interactive import InteractivePolygonGeofence
from .timer import Timer


class TailgatingDetector(BaseDetector):
    """Comprehensive tailgating detection using geofence-based approach"""
    geofence_manager: Optional[GeofenceManager]

    def __init__(self, config: Dict, timer: Timer, mode: str = "assume_first_authorized",
                 door_geofence: Optional[GeofenceManager | InteractivePolygonGeofence] = None,
                 frame_width: int = 640, frame_height: int = 480):
        """
        Initialize TailgatingDetector following BaseDetector interface
        
        Args:
            config: Configuration dictionary with tailgating parameters
            timer: Timer object for time calculations
            mode: "assume_first_authorized" or "pure_proximity"
            door_geofence: Geofence object or GeofenceManager for door area detection
            frame_width: Frame width for fallback calculations
            frame_height: Frame height for fallback calculations
        """
        super().__init__(config, timer)
        
        self.cfg = config.get('tailgating', {})
        self.mode = mode
        self.frame_width = frame_width
        self.frame_height = frame_height

        
        # Handle both GeofenceManager and direct geofence objects
        if isinstance(door_geofence, GeofenceManager):
            self.geofence_manager = door_geofence
            self.door_geofence = door_geofence.door_geofence
            print(f"DEBUG: Using GeofenceManager, door_geofence: {self.door_geofence}")
        else:  # It's a direct geofence object or None
            self.geofence_manager = None
            self.door_geofence = door_geofence
            print(f"DEBUG: Using direct door_geofence: {self.door_geofence}")
        
        # Debug the geofence setup
        if self.door_geofence:
            if self.door_geofence and self.door_geofence.points is not None:
                print(f"DEBUG: Geofence has {len(self.door_geofence.points)} points: {self.door_geofence.points}")
            else:
                print(f"DEBUG: Geofence object type: {type(self.door_geofence)}")
        else:
            print("DEBUG: No geofence provided to TailgatingDetector")
        
        # Tailgating detection parameters
        self.tailgating_distance_threshold = self.cfg.get('distance_threshold', 120.0)
        self.tailgating_time_threshold = self.cfg.get('time_threshold', 2.0)
        self.following_distance_threshold = self.cfg.get('following_distance', 150.0)
        self.group_formation_time = self.cfg.get('group_formation_time', 3.0)
        self.suspicious_gap_threshold = self.cfg.get('suspicious_gap', 1.0)
        self.door_open_timeout = self.cfg.get('door_open_timeout', 8.0)
        self.door_alert_interval = self.cfg.get('door_alert_interval', 5.0)
        # Grace period before declaring door closed (seconds)
        self.door_close_grace = self.cfg.get('door_close_grace', 1.0)
        # Geofence overlap threshold: fraction of bbox-edge points that must lie inside
        # Default 0.70 (70%) for 'mostly inside'. Make configurable to handle bbox offsets.
        self.geofence_overlap_threshold = self.cfg.get('geofence_overlap_threshold', 0.70)
        
        # Convert time-based thresholds to frame-based
        self.tailgating_time_threshold_frames = self.timer.seconds_to_frames(self.tailgating_time_threshold)
        self.door_open_timeout_frames = self.timer.seconds_to_frames(self.door_open_timeout)
        self.group_formation_time_frames = self.timer.seconds_to_frames(self.group_formation_time)
        self.door_alert_interval_frames = self.timer.seconds_to_frames(self.door_alert_interval)
        
        # Person tracking state
        self.tailgate_persons = {}
        self.people_in_door_geofence = set()
        self.people_geofence_history = defaultdict(list)
        
        # Door state tracking
        self.door_open_since_frame = None
        self.last_door_alert_frame = None
        self.flagged_suspicious_entries = set()
        
        # State for assume_first_authorized mode
        self.door_was_closed = True
        self.authorized_id = None
        self.unauthorized_ids = set()
        self.last_door_closed_frame = 0
        
        # Legacy fallback parameters
        self.door_threshold_y = self.cfg.get('door_threshold_y', 300)
        
        # Tailgating buffer for legacy compatibility
        self.tailgate_buffer = deque()
    
    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        """
        Main analysis method following BaseDetector interface
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of DetectionEvent objects
        """
        detection_events = []
        
        # Filter to only analyze humans (class 0)
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        # Debug logging every 30 frames
        if self.timer.frame % 30 == 0:
            print(f"Frame {self.timer.frame}: Processing {len(human_objects)} tracked human objects")
            print(f"People in geofence: {len(self.people_in_door_geofence)}")
            print(f"Total tracked people: {len(self.tailgate_persons)}")
        
        # Update tracking for all objects
        for obj in human_objects:
            tid = obj.get("track_id")
            if tid is None:
                continue
                
            # Handle different tlbr formats
            tlbr = obj.get("tlbr")
            if tlbr is None and "bbox" in obj:
                # Convert bbox [x, y, w, h] to tlbr [top, left, bottom, right]
                bbox = obj["bbox"]
                bbox = cast(List[float], bbox)
                tlbr = (bbox[1], bbox[0], bbox[1] + bbox[3], bbox[0] + bbox[2])
            
            if tlbr is not None:
                cx, cy = self.center_from_tlbr(tlbr)
                self.update_person_tracking(tid, cx, cy, tlbr)
        
        # Update door state
        self.update_door_state()
        
        # Run detections and convert to DetectionEvent format
        tailgate_detections = self._run_tailgating_detection()
        
        # Log any detections
        if tailgate_detections:
            print(f"DETECTION at frame {self.timer.frame}: {len(tailgate_detections)} events")
            for detection in tailgate_detections:
                print(f"  - {detection.event_type}: {detection.description} (confidence: {detection.confidence:.2f})")
        
        for detection in tailgate_detections:
            event = DetectionEvent(
                event_type=detection.event_type,
                confidence=detection.confidence,
                track_ids=detection.track_ids,
                description=detection.description,
                timestamp=self.timer.time(),
                metadata=detection.metadata or {}
            )
            detection_events.append(event)
        
        # Cleanup old data
        self.cleanup_old_data()
        
        return detection_events
    
    def _run_tailgating_detection(self) -> List[DetectionEvent]:
        """Internal method to run tailgating detection logic"""
        detections = []
        
        # Detect door held open
        detections.extend(self.detect_door_held_open())
        
        # Main tailgating detection based on mode
        if self.mode == "assume_first_authorized":
            detections.extend(self.assume_first_authorized_detection())
        else:  # pure_proximity
            detections.extend(self.pure_proximity_detection())
        
        return detections
    
    def set_door_geofence(self, geofence):
        """Set the door geofence for detection"""
        self.door_geofence = geofence
    
    def reset_door_state(self):
        """Reset door state for assume_first_authorized mode"""
        self.door_was_closed = True
        self.authorized_id = None
        self.unauthorized_ids = set()
        self.last_door_closed_frame = self.timer.frame
    
    def update_door_state(self):
        """Update door state based on geofence occupancy"""
        # If no people in geofence, wait a short grace period before closing the door
        if not self.people_in_door_geofence:
            if not getattr(self, 'door_was_closed', True):
                # If we haven't recorded the potential close time, set it
                if getattr(self, 'last_door_closed_frame', None) is None or self.last_door_closed_frame == 0:
                    self.last_door_closed_frame = self.timer.frame
                # If the grace period has passed since last seen, reset state
                close_grace_frames = self.timer.seconds_to_frames(self.door_close_grace)
                if (self.timer.frame - self.last_door_closed_frame) >= close_grace_frames:
                    self.reset_door_state()
        else:
            # Someone is in the geofence - mark door open and clear last_door_closed_frame
            self.door_was_closed = False
            self.last_door_closed_frame = 0
    
    def check_bbox_geofence_overlap(self, tlbr) -> float:
        """
        Check what percentage of bbox edge points are inside the geofence
        Returns: percentage of edge points inside geofence (0.0 to 1.0)
        """
        if not self.door_geofence or not hasattr(self.door_geofence, 'points'):
            # No geofence defined - return 0.0 (no overlap)
            return 0.0
            
        top, left, bottom, right = tlbr
        num_points = 20
        
        edge_points = []
        # Generate points along bbox edges
        for x in np.linspace(left, right, num_points):
            edge_points.append((int(x), int(top)))
            edge_points.append((int(x), int(bottom)))
        for y in np.linspace(top, bottom, num_points):
            edge_points.append((int(left), int(y)))
            edge_points.append((int(right), int(y)))
            
        points_inside = sum(1 for point in edge_points 
                          if self.door_geofence.point_within(point))
        return points_inside / len(edge_points)
    
    def update_person_tracking(self, track_id, cx, cy, tlbr):
        """Update person tracking data for tailgating detection"""
        overlap_percent = self.check_bbox_geofence_overlap(tlbr)
        is_in_door_zone = overlap_percent >= self.geofence_overlap_threshold
        
        if track_id not in self.tailgate_persons:
            self.tailgate_persons[track_id] = {
                'first_seen_frame': self.timer.frame,
                'last_seen_frame': self.timer.frame,
                'center_history': [(cx, cy, self.timer.frame)],
                'crossed_threshold': False,
                'entry_authorized': False,
                'is_entering': False,
                'velocity': (0.0, 0.0),
                'bbox': tlbr,
                'entry_order_frame': None,
                'following_someone': False,
                'being_followed': False,
                'in_door_geofence': is_in_door_zone,
                'geofence_entry_frame': self.timer.frame if is_in_door_zone else None
            }
        else:
            person = self.tailgate_persons[track_id]
            person['last_seen_frame'] = self.timer.frame
            person['center_history'].append((cx, cy, self.timer.frame))
            
            # Keep only recent history
            if len(person['center_history']) > 10:
                person['center_history'].pop(0)
            
            # Calculate velocity (frame-based)
            if len(person['center_history']) >= 2:
                prev_x, prev_y, prev_frame = person['center_history'][-2]
                frame_diff = max(1, self.timer.frame - prev_frame)
                person['velocity'] = ((cx - prev_x) / frame_diff, (cy - prev_y) / frame_diff)
            
            # Handle geofence entry/exit
            was_in_geofence = person['in_door_geofence']
            person['in_door_geofence'] = is_in_door_zone
            
            # Check for geofence entry (crossing into door area)
            if not was_in_geofence and is_in_door_zone:
                person['geofence_entry_frame'] = self.timer.frame
                person['crossed_threshold'] = True
                person['entry_order_frame'] = self.timer.frame
                
                # Determine entry direction based on velocity
                person['is_entering'] = (abs(person['velocity'][0]) > abs(person['velocity'][1]) or 
                                       person['velocity'][1] > 0)
                
                print(f"Person {track_id} entered door geofence at frame {self.timer.frame}")
            
            # Track geofence history
            self.people_geofence_history[track_id].append({
                'frame': self.timer.frame,
                'in_geofence': is_in_door_zone,
                'position': (cx, cy)
            })
            
            # Keep only recent history
            if len(self.people_geofence_history[track_id]) > 30:
                self.people_geofence_history[track_id].pop(0)
            
            person['bbox'] = tlbr

        # Update global tracking of people in door geofence
        if is_in_door_zone:
            self.people_in_door_geofence.add(track_id)
        else:
            self.people_in_door_geofence.discard(track_id)
    
    def detect_following_behavior(self) -> List[Tuple[int, int, float]]:
        """
        Detect when one person is following another closely in the geofence
        Returns list of (follower_id, leader_id, confidence)
        """
        following_pairs = []
        current_frame = self.timer.frame
        
        # Get people who entered the geofence recently
        recent_entrants = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if (person.get('geofence_entry_frame') and 
                current_frame - person['geofence_entry_frame'] < self.group_formation_time_frames)
        ]
        
        if len(recent_entrants) < 2:
            return following_pairs
        
        # Sort by geofence entry order
        recent_entrants.sort(key=lambda x: x[1]['geofence_entry_frame'])
        
        for i in range(1, len(recent_entrants)):
            follower_id, follower = recent_entrants[i]
            leader_id, leader = recent_entrants[i-1]
            
            # Check if follower is close to leader
            if (follower['center_history'] and leader['center_history']):
                follower_pos = follower['center_history'][-1][:2]
                leader_pos = leader['center_history'][-1][:2]
                distance = self.calculate_distance(follower_pos, leader_pos)
                
                # Check timing (how quickly did follower follow leader)
                time_gap_frames = follower['geofence_entry_frame'] - leader['geofence_entry_frame']
                time_gap_seconds = self.timer.frames_to_seconds(time_gap_frames)
                
                # Calculate confidence based on distance and timing
                distance_score = max(0, 1 - (distance / self.following_distance_threshold))
                timing_score = max(0, 1 - (time_gap_seconds / self.tailgating_time_threshold))
                confidence = (distance_score * 0.6 + timing_score * 0.4)
                
                if confidence > 0.5:
                    following_pairs.append((follower_id, leader_id, confidence))
        
        return following_pairs
    
    def detect_door_held_open(self) -> List[DetectionEvent]:
        """Detect when door is held open too long"""
        detections = []
        people_in_door = list(self.people_in_door_geofence)
        
        if len(people_in_door) > 0:
            if self.door_open_since_frame is None:
                self.door_open_since_frame = self.timer.frame
                self.last_door_alert_frame = None
            
            # Check if door has been open long enough
            door_open_duration_frames = self.timer.frame - self.door_open_since_frame
            door_open_duration_seconds = self.timer.frames_to_seconds(door_open_duration_frames)
           
            if door_open_duration_frames >= self.door_open_timeout_frames:
                should_alert = (self.last_door_alert_frame is None or 
                              (self.timer.frame - self.last_door_alert_frame) >= self.door_alert_interval_frames)
                
                if should_alert:
                    detections.append(DetectionEvent(
                        detected=True,
                        confidence=0.7,
                        event_type=EventType.DOOR_HELD_OPEN.value,
                        track_ids=people_in_door,
                        description=f"Door geofence occupied for {door_open_duration_seconds:.1f} seconds",
                        metadata={
                            'is_tailgating': True,
                        }
                    ))
                    self.last_door_alert_frame = self.timer.frame
        else:
            # Door is clear, reset timers
            self.door_open_since_frame = None
            self.last_door_alert_frame = None
        
        return detections
    
    def assume_first_authorized_detection(self) -> List[DetectionEvent]:
        """Detection mode: first entry after door closes is authorized"""
        detections = []
        current_ids_with_overlap = {}
        
        # Check people currently in door geofence with significant overlap
        for tid in self.people_in_door_geofence:
            if tid in self.tailgate_persons:
                person = self.tailgate_persons[tid]
                if 'bbox' in person:
                    overlap = self.check_bbox_geofence_overlap(person['bbox'])
                    if overlap >= self.geofence_overlap_threshold:  # Only consider significantly inside people
                        current_ids_with_overlap[tid] = overlap

        if not hasattr(self, 'door_was_closed'):
            self.reset_door_state()
            
        # Process each person in geofence
        for tid, overlap in current_ids_with_overlap.items():
            if self.authorized_id is None:
                # First entry after door closed - authorize
                self.authorized_id = tid
                detections.append(DetectionEvent(
                    detected=True,
                    confidence=0.9,
                    event_type=EventType.VALID_ENTRY.value,
                    track_ids=[tid],
                    description="Authorized entry after door closed",
                    metadata={'is_tailgating': False}
                ))
            elif tid != self.authorized_id and tid not in self.unauthorized_ids:
                # Additional entry while door open - tailgating
                if overlap >= self.geofence_overlap_threshold:
                    self.unauthorized_ids.add(tid)
                    detections.append(DetectionEvent(
                        detected=True,
                        confidence=0.95,
                        event_type=EventType.TAILGATING.value,
                        track_ids=[tid],
                        description=f"Tailgating: ID {tid} entered while door open (authorized: {self.authorized_id})",
                        metadata={'is_tailgating': True}
                    ))
        
        # Check for suspicious entry (appeared inside geofence without crossing)
        for tid in self.people_in_door_geofence:
            person = self.tailgate_persons.get(tid)
            if (tid not in self.flagged_suspicious_entries and 
                person and person.get('geofence_entry_frame') == person.get('first_seen_frame')):
                # Person appeared inside geofence on first detection (suspicious)
                self.flagged_suspicious_entries.add(tid)
                detections.append(DetectionEvent(
                    detected=True,
                    metadata={'is_tailgating': True},
                    confidence=1.0,
                    event_type=EventType.GEOFENCE_BREACH.value,
                    track_ids=[tid],
                    description=f"Suspicious entry: ID {tid} appeared inside geofence without crossing"
                ))
        
        return detections
    
    def pure_proximity_detection(self) -> List[DetectionEvent]:
        """Detection mode: pure proximity-based detection without authorization assumptions"""
        detections = []
        current_frame = self.timer.frame
        
        # Get recent geofence entrants
        recent_entrants = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if (person.get('geofence_entry_frame') and 
                current_frame - person['geofence_entry_frame'] < self.group_formation_time_frames)
        ]
        
        if len(recent_entrants) < 2:
            return detections
        
        # Detect close following in geofence
        following_pairs = self.detect_following_behavior()
        
        if following_pairs:
            # Find clusters of people in geofence
            people_positions = {}
            for tid, person in recent_entrants:
                if person['center_history']:
                    people_positions[tid] = person['center_history'][-1][:2]
            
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
                        
                        if distance < self.tailgating_distance_threshold:
                            cluster.append(other_tid)
                
                if len(cluster) > 1:
                    tight_groups.append(cluster)
                    processed.update(cluster)
            
            # Generate detections based on group patterns
            for group in tight_groups:
                if len(group) >= 3:
                    # Large group detected
                    detections.append(DetectionEvent(
                        detected=True,
                        metadata={'is_tailgating': True},
                        confidence=0.7,
                        event_type=EventType.GROUP_TAILGATING.value,
                        track_ids=group,
                        description=f"Suspicious geofence group entry: {len(group)} people in tight formation"
                    ))
                elif len(group) == 2:
                    # Check timing for pairs
                    tid1, tid2 = group
                    person1 = self.tailgate_persons[tid1]
                    person2 = self.tailgate_persons[tid2]
                    
                    frame1 = person1.get('geofence_entry_frame', 0)
                    frame2 = person2.get('geofence_entry_frame', 0)
                    time_gap_frames = abs(frame1 - frame2)
                    time_gap_seconds = self.timer.frames_to_seconds(time_gap_frames)
                    
                    if time_gap_seconds < self.suspicious_gap_threshold:
                        detections.append(DetectionEvent(
                            detected=True,
                            metadata={'is_tailgating': True},
                            confidence=0.6,
                            event_type=EventType.SUSPICIOUS_FOLLOWING.value,
                            track_ids=group,
                            description=f"Suspicious geofence following: {time_gap_seconds:.1f}s gap"
                        ))
        
        return detections
    
    def cleanup_old_data(self):
        """Clean up old tracking data to prevent memory leaks"""
        cleanup_frame_threshold = self.timer.seconds_to_frames(15.0)
        
        # Clean up person tracking data
        self.tailgate_persons = {
            tid: person for tid, person in self.tailgate_persons.items()
            if self.timer.frame - person['last_seen_frame'] < cleanup_frame_threshold
        }
        
        # Clean up geofence tracking
        self.people_in_door_geofence = {
            tid for tid in self.people_in_door_geofence 
            if tid in self.tailgate_persons
        }
        
        # Clean up history
        for tid in list(self.people_geofence_history.keys()):
            if tid not in self.tailgate_persons:
                del self.people_geofence_history[tid]
    
    def draw_geofence(self, frame):
        """Draw geofence visualization on frame"""
        import cv2
        
        
        if self.geofence_manager:
            return self.geofence_manager.draw_geofence(frame)
        
        if self.door_geofence is None:
            print("DEBUG: door_geofence is None!")
            cv2.putText(frame, "ERROR: No geofence defined", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame
        
        # Check if it's just a list of points instead of a geofence object
        if isinstance(self.door_geofence, list):
            points = self.door_geofence
        elif hasattr(self.door_geofence, 'points'):
            if self.door_geofence.points:
                points = self.door_geofence.points
            else:
                print("DEBUG: points attribute is None or empty")
                points = None
        else:
            print(f"DEBUG: door_geofence has no recognizable points structure")
            print(f"DEBUG: Available attributes: {dir(self.door_geofence)}")
            cv2.putText(frame, "ERROR: Invalid geofence format", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame
        
        if not points or len(points) == 0:
            print("DEBUG: points list is empty!")
            cv2.putText(frame, "ERROR: Empty geofence points", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame
        
        try:
            # Convert points to numpy array
            points_array = np.array(points, np.int32)
            points_array = points_array.reshape((-1, 1, 2))
            
            # Draw filled polygon with transparency
            overlay = frame.copy()
            cv2.fillPoly(overlay, [points_array], (0, 255, 255))  # Yellow fill
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # Draw polygon outline
            cv2.polylines(frame, [points_array], True, (0, 255, 255), 3)  # Yellow outline
            
            # Draw corner points
            for point in points:
                cv2.circle(frame, tuple(point), 8, (0, 255, 255), -1)
            
        except Exception as e:
            print(f"DEBUG: Error drawing geofence: {e}")
            cv2.putText(frame, f"ERROR: Drawing failed - {str(e)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Always draw status info
        status_y = 60
        cv2.putText(frame, f"Geofence: {len(points) if points else 0} points", 
                   (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        status_y += 30
        cv2.putText(frame, f"People in geofence: {len(self.people_in_door_geofence)}", 
                   (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame
    
    def get_status(self) -> Dict:
        """Get current tailgating detector status"""
        return {
            'mode': self.mode,
            'people_in_geofence': len(self.people_in_door_geofence),
            'tracked_people': len(self.tailgate_persons),
            'authorized_id': getattr(self, 'authorized_id', None),
            'unauthorized_count': len(getattr(self, 'unauthorized_ids', set())),
            'door_state': 'closed' if getattr(self, 'door_was_closed', True) else 'open',
            'door_open_duration': (
                self.timer.frames_to_seconds(self.timer.frame - self.door_open_since_frame)
                if self.door_open_since_frame else 0
            ),
            'geofence_defined': self.door_geofence is not None and hasattr(self.door_geofence, 'points')
        }
    
    # Legacy compatibility methods
    def register_entry_line(self, tid):
        """Legacy method for backward compatibility with existing code"""
        ts = self.timer.time()
        if self.tailgate_persons.get(tid):
            cx, cy = self.tailgate_persons[tid]['center_history'][-1][:2]
        else:
            cx, cy = 0, 0
        
        self.tailgate_buffer.append((tid, ts, cx, cy))
        
        # Clean old entries
        window = self.cfg.get('time_window_sec', 5.0)
        while self.tailgate_buffer and (ts - self.tailgate_buffer[0][1] > window):
            self.tailgate_buffer.popleft()
        
        # Check for tailgating using new detection
        tailgate_detections = self._run_tailgating_detection()
        
        for detection in tailgate_detections:
            if tid in detection.track_ids and detection.detected:
                is_tailgating = False
                if detection.metadata:
                    is_tailgating = detection.metadata.get('is_tailgating', False)
                return is_tailgating, detection.track_ids
        
        # Fallback to simple logic
        tids = {x[0] for x in self.tailgate_buffer}
        if len(tids) >= 2:
            return True, list(tids)
        
        return False, []
    
    def detect(self, tracked_objs) -> List[DetectionEvent]:
        """Legacy method - calls analyze and converts back to DetectionEvent format"""
        detection_events = self.analyze(tracked_objs)
        
        # Convert back to DetectionEvent format for backward compatibility
        tailgate_detections = []
        for event in detection_events:
            detection = DetectionEvent(
                detected=True,
                confidence=event.confidence,
                event_type=event.event_type,
                track_ids=event.track_ids,
                description=event.description,
                metadata={**(event.metadata or {}), 'is_tailgating': event.event_type != EventType.VALID_ENTRY.value}
            )
            tailgate_detections.append(detection)
        
        return tailgate_detections