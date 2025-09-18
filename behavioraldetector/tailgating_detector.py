"""
Tailgating Detection Module
Handles all tailgating-related detection logic using geofence-based approach
"""

import numpy as np
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from utils import now_ts

@dataclass
class TailgateDetection:
    """Detection result for tailgating behaviors"""
    detected: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str
    is_tailgating: bool = True
    metadata: Optional[Dict] = None

class TailgatingDetector:
    """Comprehensive tailgating detection using geofence-based approach"""
    
    def __init__(self, cfg, fps, mode="assume_first_authorized", 
                 door_geofence=None, frame_width=640, frame_height=480):
        """
        Initialize TailgatingDetector
        
        Args:
            cfg: Configuration dictionary with tailgating parameters
            fps: Frames per second for time calculations
            mode: "assume_first_authorized" or "pure_proximity"
            door_geofence: Geofence object for door area detection
            frame_width: Frame width for fallback calculations
            frame_height: Frame height for fallback calculations
        """
        self.cfg = cfg.get('tailgating', {})
        self.fps = fps
        self.mode = mode
        self.frame_count = 0
        self.door_geofence = door_geofence
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Tailgating detection parameters
        self.tailgating_distance_threshold = self.cfg.get('distance_threshold', 120.0)
        self.tailgating_time_threshold = self.cfg.get('time_threshold', 2.0)
        self.following_distance_threshold = self.cfg.get('following_distance', 150.0)
        self.group_formation_time = self.cfg.get('group_formation_time', 3.0)
        self.suspicious_gap_threshold = self.cfg.get('suspicious_gap', 1.0)
        self.door_open_timeout = self.cfg.get('door_open_timeout', 8.0)
        self.door_alert_interval = self.cfg.get('door_alert_interval', 10.0)
        
        # Convert time-based thresholds to frame-based
        self.tailgating_time_threshold_frames = int(self.tailgating_time_threshold * self.fps)
        self.door_open_timeout_frames = int(self.door_open_timeout * self.fps)
        self.group_formation_time_frames = int(self.group_formation_time * self.fps)
        self.door_alert_interval_frames = int(self.door_alert_interval * self.fps)
        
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
    
    def set_door_geofence(self, geofence):
        """Set the door geofence for detection"""
        self.door_geofence = geofence
    
    def update_frame_count(self, frame_count):
        """Update the current frame count"""
        self.frame_count = frame_count
    
    def reset_door_state(self):
        """Reset door state for assume_first_authorized mode"""
        self.door_was_closed = True
        self.authorized_id = None
        self.unauthorized_ids = set()
        self.last_door_closed_frame = self.frame_count
    
    def update_door_state(self):
        """Update door state based on geofence occupancy"""
        if not self.people_in_door_geofence:
            if not getattr(self, 'door_was_closed', True):
                self.reset_door_state()
        else:
            self.door_was_closed = False
    
    def center_from_tlbr(self, tlbr):
        """Extract center point from bounding box"""
        y1, x1, y2, x2 = tlbr
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy
    
    def check_bbox_geofence_overlap(self, tlbr) -> float:
        """
        Check what percentage of bbox edge points are inside the geofence
        Returns: percentage of edge points inside geofence (0.0 to 1.0)
        """
        if not self.door_geofence or not self.door_geofence.points:
            # Fallback to Y-threshold method
            return 1.0 if tlbr[0] > self.door_threshold_y else 0.0
            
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
    
    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def update_person_tracking(self, track_id, cx, cy, tlbr):
        """Update person tracking data for tailgating detection"""
        overlap_percent = self.check_bbox_geofence_overlap(tlbr)
        is_in_door_zone = overlap_percent >= 0.75  # 75% overlap threshold
        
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
                'following_someone': False,
                'being_followed': False,
                'in_door_geofence': is_in_door_zone,
                'geofence_entry_frame': self.frame_count if is_in_door_zone else None
            }
        else:
            person = self.tailgate_persons[track_id]
            person['last_seen_frame'] = self.frame_count
            person['center_history'].append((cx, cy, self.frame_count))
            
            # Keep only recent history
            if len(person['center_history']) > 10:
                person['center_history'].pop(0)
            
            # Calculate velocity (frame-based)
            if len(person['center_history']) >= 2:
                prev_x, prev_y, prev_frame = person['center_history'][-2]
                frame_diff = max(1, self.frame_count - prev_frame)
                person['velocity'] = ((cx - prev_x) / frame_diff, (cy - prev_y) / frame_diff)
            
            # Handle geofence entry/exit
            was_in_geofence = person['in_door_geofence']
            person['in_door_geofence'] = is_in_door_zone
            
            # Check for geofence entry (crossing into door area)
            if not was_in_geofence and is_in_door_zone:
                person['geofence_entry_frame'] = self.frame_count
                person['crossed_threshold'] = True
                person['entry_order_frame'] = self.frame_count
                
                # Determine entry direction based on velocity
                person['is_entering'] = (abs(person['velocity'][0]) > abs(person['velocity'][1]) or 
                                       person['velocity'][1] > 0)
                
                print(f"Person {track_id} entered door geofence at frame {self.frame_count}")
            
            # Track geofence history
            self.people_geofence_history[track_id].append({
                'frame': self.frame_count,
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
        current_frame = self.frame_count
        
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
                time_gap_seconds = time_gap_frames / self.fps
                
                # Calculate confidence based on distance and timing
                distance_score = max(0, 1 - (distance / self.following_distance_threshold))
                timing_score = max(0, 1 - (time_gap_seconds / self.tailgating_time_threshold))
                confidence = (distance_score * 0.6 + timing_score * 0.4)
                
                if confidence > 0.5:
                    following_pairs.append((follower_id, leader_id, confidence))
        
        return following_pairs
    
    def detect_door_held_open(self) -> List[TailgateDetection]:
        """Detect when door is held open too long"""
        detections = []
        people_in_door = list(self.people_in_door_geofence)
        
        if len(people_in_door) > 0:
            if self.door_open_since_frame is None:
                self.door_open_since_frame = self.frame_count
                self.last_door_alert_frame = None
            
            # Check if door has been open long enough
            door_open_duration_frames = self.frame_count - self.door_open_since_frame
            door_open_duration_seconds = door_open_duration_frames / self.fps
           
            if door_open_duration_frames >= self.door_open_timeout_frames:
                should_alert = (self.last_door_alert_frame is None or 
                              (self.frame_count - self.last_door_alert_frame) >= self.door_alert_interval_frames)
                
                if should_alert:
                    detections.append(TailgateDetection(
                        detected=True,
                        is_tailgating=True,
                        confidence=0.7,
                        event_type="door_held_open",
                        track_ids=people_in_door,
                        description=f"Door geofence occupied for {door_open_duration_seconds:.1f} seconds"
                    ))
                    self.last_door_alert_frame = self.frame_count
        else:
            # Door is clear, reset timers
            self.door_open_since_frame = None
            self.last_door_alert_frame = None
        
        return detections
    
    def assume_first_authorized_detection(self) -> List[TailgateDetection]:
        """Detection mode: first entry after door closes is authorized"""
        detections = []
        current_ids_with_overlap = {}
        
        # Check people currently in door geofence with significant overlap
        for tid in self.people_in_door_geofence:
            if tid in self.tailgate_persons:
                person = self.tailgate_persons[tid]
                if 'bbox' in person:
                    overlap = self.check_bbox_geofence_overlap(person['bbox'])
                    if overlap >= 0.75:  # Only consider significantly inside people
                        current_ids_with_overlap[tid] = overlap

        if not hasattr(self, 'door_was_closed'):
            self.reset_door_state()
            
        # Process each person in geofence
        for tid, overlap in current_ids_with_overlap.items():
            if self.authorized_id is None:
                # First entry after door closed - authorize
                self.authorized_id = tid
                detections.append(TailgateDetection(
                    detected=True,
                    is_tailgating=False,
                    confidence=0.9,
                    event_type="valid_entry",
                    track_ids=[tid],
                    description="Authorized entry after door closed"
                ))
            elif tid != self.authorized_id and tid not in self.unauthorized_ids:
                # Additional entry while door open - tailgating
                if overlap >= 0.75:
                    self.unauthorized_ids.add(tid)
                    detections.append(TailgateDetection(
                        detected=True,
                        is_tailgating=True,
                        confidence=0.95,
                        event_type="tailgating",
                        track_ids=[tid],
                        description=f"Tailgating: ID {tid} entered while door open (authorized: {self.authorized_id})"
                    ))
        
        # Check for suspicious entry (appeared inside geofence without crossing)
        for tid in self.people_in_door_geofence:
            person = self.tailgate_persons.get(tid)
            if (tid not in self.flagged_suspicious_entries and 
                person and person.get('geofence_entry_frame') == person.get('first_seen_frame')):
                # Person appeared inside geofence on first detection (suspicious)
                self.flagged_suspicious_entries.add(tid)
                detections.append(TailgateDetection(
                    detected=True,
                    is_tailgating=True,
                    confidence=1.0,
                    event_type="suspicious_entry",
                    track_ids=[tid],
                    description=f"Suspicious entry: ID {tid} appeared inside geofence without crossing"
                ))
        
        return detections
    
    def pure_proximity_detection(self) -> List[TailgateDetection]:
        """Detection mode: pure proximity-based detection without authorization assumptions"""
        detections = []
        current_frame = self.frame_count
        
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
                    detections.append(TailgateDetection(
                        detected=True,
                        is_tailgating=True,
                        confidence=0.7,
                        event_type="group_tailgating",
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
                    time_gap_seconds = time_gap_frames / self.fps
                    
                    if time_gap_seconds < self.suspicious_gap_threshold:
                        detections.append(TailgateDetection(
                            detected=True,
                            is_tailgating=True,
                            confidence=0.6,
                            event_type="suspicious_following",
                            track_ids=group,
                            description=f"Suspicious geofence following: {time_gap_seconds:.1f}s gap"
                        ))
        
        return detections
    
    def cleanup_old_data(self):
        """Clean up old tracking data to prevent memory leaks"""
        cleanup_frame_threshold = 15.0 * self.fps
        
        # Clean up person tracking data
        self.tailgate_persons = {
            tid: person for tid, person in self.tailgate_persons.items()
            if self.frame_count - person['last_seen_frame'] < cleanup_frame_threshold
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
    
    def register_entry_line(self, tid):
        """Legacy method for backward compatibility with existing code"""
        ts = now_ts()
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
        tailgate_detections = self.detect([])  # Use existing tracking data
        
        for detection in tailgate_detections:
            if tid in detection.track_ids and detection.detected:
                return detection.is_tailgating, detection.track_ids
        
        # Fallback to simple logic
        tids = {x[0] for x in self.tailgate_buffer}
        if len(tids) >= 2:
            return True, list(tids)
        
        return False, []
    
    def detect(self, tracked_objs) -> List[TailgateDetection]:
        """
        Main detection method for tailgating behaviors
        
        Args:
            tracked_objs: List of tracked objects with 'track_id' and 'tlbr' keys
            
        Returns:
            List of TailgateDetection objects
        """
        detections = []
        
        # Update tracking for all objects
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.update_person_tracking(tid, cx, cy, tlbr)
        
        # Update door state
        self.update_door_state()
        
        # Detect door held open
        detections.extend(self.detect_door_held_open())
        
        # Main tailgating detection based on mode
        if self.mode == "assume_first_authorized":
            detections.extend(self.assume_first_authorized_detection())
        else:  # pure_proximity
            detections.extend(self.pure_proximity_detection())
        
        # Cleanup old data
        self.cleanup_old_data()
        
        return detections
    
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
                (self.frame_count - self.door_open_since_frame) / self.fps 
                if self.door_open_since_frame else 0
            ),
            'geofence_defined': self.door_geofence is not None and hasattr(self.door_geofence, 'points')
        }