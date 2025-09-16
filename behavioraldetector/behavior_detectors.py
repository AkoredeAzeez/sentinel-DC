import numpy as np
import cv2
from collections import deque, defaultdict
from utils import now_ts, dump_event
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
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

@dataclass
class TailgateDetection:
    """Enhanced detection result for tailgating"""
    is_tailgating: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str

class BehaviorManager:
    # --- Tailgating state tracking ---
    def reset_door_state(self):
        self.door_was_closed = True
        self.authorized_id = None
        self.unauthorized_ids = set()
        self.last_door_closed_frame = self.frame_count

    def update_door_state(self):
        # Called every frame after update_tracks
        # If geofence is empty, reset state
        if not self.people_in_door_geofence:
            if not getattr(self, 'door_was_closed', True):
                self.reset_door_state()
        else:
            self.door_was_closed = False
    def __init__(self, cfg, fps, mode="assume_first_authorized", video_source=None, 
                 door_geofence_points=None, frame_width=640, frame_height=480):
        """
        Initialize BehaviorManager with geofence-based door detection
        
        Args:
            cfg: Configuration dictionary
            fps: Frames per second
            mode: "assume_first_authorized" or "pure_proximity"
            video_source: Video source for interactive geofence creation
            door_geofence_points: Pre-defined door geofence points [(x1,y1), (x2,y2), ...]
            frame_width: Frame width for geofence
            frame_height: Frame height for geofence
        """
        # Track which IDs have been flagged for suspicious entry (to avoid repeated flags)
        self.flagged_suspicious_entries = set()
        # Track active alerts until IDs leave the frame
        self.active_alerts = []  # List of (event_type, track_ids, description) tuples
        self.cfg = cfg
        self.fps = fps
        self.mode = mode
        self.frame_count = 0
        self.video_source = video_source
        
        # Initialize door geofence
        self.door_geofence = None
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        if door_geofence_points:
            # Use pre-defined geofence points
            self.door_geofence = Geofence(frame_width, frame_height)
            self.door_geofence.points = door_geofence_points
            print(f"Door geofence initialized with {len(door_geofence_points)} points")
        elif video_source:
            # Create geofence interactively
            self.setup_door_geofence_interactively()
        else:
            print("Warning: No door geofence defined. Falling back to Y-threshold method.")
        
        # Existing behavior tracking
        self.positions = defaultdict(lambda: deque(maxlen=300))
        self.last_velocity = {}
        self.loiter_flags = set()
        self.clustering_state = {}
        
        # GEOFENCE-BASED TAILGATING DETECTION
        self.tailgate_buffer = deque()
        self.tailgate_persons = {}
        
        # Legacy fallback parameters (if no geofence)
        self.door_threshold_y = cfg.get('tailgating', {}).get('door_threshold_y', 300)
        self.entry_zone_width = cfg.get('tailgating', {}).get('entry_zone_width', 200)
        
        # Tailgating detection parameters
        self.tailgating_distance_threshold = cfg.get('tailgating', {}).get('distance_threshold', 120.0)
        self.tailgating_time_threshold = cfg.get('tailgating', {}).get('time_threshold', 2.0)
        self.door_open_since_frame = None
        self.door_open_timeout = cfg.get('tailgating', {}).get('door_open_timeout', 8.0)
        
        # DOOR HELD OPEN ALERT INTERVAL CONTROL
        self.door_alert_interval = cfg.get('tailgating', {}).get('door_alert_interval', 10.0)
        self.last_door_alert_frame = None
        
        # Enhanced parameters for card-free detection
        self.following_distance_threshold = cfg.get('tailgating', {}).get('following_distance', 150.0)
        self.group_formation_time = cfg.get('tailgating', {}).get('group_formation_time', 3.0)
        self.suspicious_gap_threshold = cfg.get('tailgating', {}).get('suspicious_gap', 1.0)
        self.authorized_person_timeout = cfg.get('tailgating', {}).get('authorized_timeout', 5.0)
        
        # Person proximity tracking
        self.person_proximity_history = defaultdict(list)
        self.clustering_time_threshold = cfg.get('clustering', {}).get('time_threshold', 120.0)
        
        # Track authorized entries
        self.recent_authorized_entries = deque()
        
        # Convert time-based thresholds to frame-based
        self.tailgating_time_threshold_frames = int(self.tailgating_time_threshold * self.fps)
        self.door_open_timeout_frames = int(self.door_open_timeout * self.fps)
        self.group_formation_time_frames = int(self.group_formation_time * self.fps)
        self.door_alert_interval_frames = int(self.door_alert_interval * self.fps)
        
        # Track people in door geofence
        self.people_in_door_geofence = set()
        self.people_geofence_history = defaultdict(list)  # Track entry/exit history

    def setup_door_geofence_interactively(self):
        """Setup door geofence interactively using the video source"""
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
        print(f"Door geofence updated with {len(points)} points")

    def check_bbox_geofence_overlap(self, tlbr) -> float:
        """
        Check what percentage of bbox edge points are inside the geofence
        tlbr: [top, left, bottom, right] coordinates
        Returns: percentage of edge points inside geofence (0.0 to 1.0)
        """
        if not self.door_geofence or not self.door_geofence.points:
            # Fallback to Y-threshold method
            return 1.0 if tlbr[0] > self.door_threshold_y else 0.0
            
        # Generate points along the edges of the bbox
        top, left, bottom, right = tlbr
        num_points = 20  # Number of points to check per edge
        
        edge_points = []
        # Top edge
        for x in np.linspace(left, right, num_points):
            edge_points.append((int(x), int(top)))
        # Bottom edge
        for x in np.linspace(left, right, num_points):
            edge_points.append((int(x), int(bottom)))
        # Left edge
        for y in np.linspace(top, bottom, num_points):
            edge_points.append((int(left), int(y)))
        # Right edge
        for y in np.linspace(top, bottom, num_points):
            edge_points.append((int(right), int(y)))
            
        # Count points inside geofence
        points_inside = sum(1 for point in edge_points 
                          if self.door_geofence.point_within(point))
        return points_inside / len(edge_points)

    def is_in_door_geofence(self, x: int, y: int) -> bool:
        """Check if a point is inside the door geofence"""
        if not self.door_geofence or not self.door_geofence.points:
            # Fallback to Y-threshold method
            return y > self.door_threshold_y
        
        return self.door_geofence.point_within((x, y))

    def center_from_tlbr(self, tlbr):
        y1, x1, y2, x2 = tlbr
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy

    def update_tracks(self, tracked_objs):
        # Increment frame counter
        self.frame_count += 1
        ts = now_ts()
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.positions[tid].append((cx, cy, ts))
            # Update tailgating person tracking with geofence-based data
            self.update_tailgate_person_geofence(tid, cx, cy, self.frame_count, tlbr)
        # --- Door state update ---
        self.update_door_state()

    def update_tailgate_person_geofence(self, track_id, cx, cy, frame_num, tlbr):
        """Update person data for geofence-based tailgating detection"""
        # Check percentage of bbox inside geofence
        overlap_percent = self.check_bbox_geofence_overlap(tlbr)
        is_in_door_zone = overlap_percent >= 0.75  # 75% of edge points must be inside
        
        if track_id not in self.tailgate_persons:
            self.tailgate_persons[track_id] = {
                'first_seen_frame': frame_num,
                'last_seen_frame': frame_num,
                'center_history': [(cx, cy, frame_num)],
                'crossed_threshold': False,
                'entry_authorized': False,
                'is_entering': False,
                'velocity': (0.0, 0.0),
                'bbox': tlbr,
                'entry_order_frame': None,
                'following_someone': False,
                'being_followed': False,
                'in_door_geofence': is_in_door_zone,
                'geofence_entry_frame': frame_num if is_in_door_zone else None
            }
        else:
            person = self.tailgate_persons[track_id]
            person['last_seen_frame'] = frame_num
            person['center_history'].append((cx, cy, frame_num))
            if len(person['center_history']) > 10:
                person['center_history'].pop(0)
            
            # Calculate velocity (frame-based)
            if len(person['center_history']) >= 2:
                prev_x, prev_y, prev_frame = person['center_history'][-2]
                frame_diff = max(1, frame_num - prev_frame)
                person['velocity'] = ((cx - prev_x) / frame_diff, (cy - prev_y) / frame_diff)
            
            # Handle geofence entry/exit
            was_in_geofence = person['in_door_geofence']
            person['in_door_geofence'] = is_in_door_zone
            
            # Check for geofence entry (crossing into door area)
            if not was_in_geofence and is_in_door_zone:
                person['geofence_entry_frame'] = frame_num
                person['crossed_threshold'] = True
                person['entry_order_frame'] = frame_num
                
                # Determine entry direction based on velocity
                person['is_entering'] = abs(person['velocity'][0]) > abs(person['velocity'][1]) or person['velocity'][1] > 0
                
                print(f"Person {track_id} entered door geofence at frame {frame_num}")
            
            # Track geofence history
            self.people_geofence_history[track_id].append({
                'frame': frame_num,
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

    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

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

    def detect_enhanced_tailgating(self) -> List[TailgateDetection]:
        """Enhanced tailgating detection using geofence instead of Y-threshold"""
        detections = []
        current_frame = self.frame_count
        
        # DOOR HELD OPEN DETECTION (using geofence)
        people_in_door = list(self.people_in_door_geofence)
        
        if len(people_in_door) > 0:
            if self.door_open_since_frame is None:
                self.door_open_since_frame = current_frame
                self.last_door_alert_frame = None
            
            # Check if door has been open long enough
            door_open_duration_frames = current_frame - self.door_open_since_frame
            door_open_duration_seconds = door_open_duration_frames / self.fps
           
            if door_open_duration_frames >= self.door_open_timeout_frames:
                should_alert = (self.last_door_alert_frame is None or 
                              (current_frame - self.last_door_alert_frame) >= self.door_alert_interval_frames)
                
                if should_alert:
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.7,
                        event_type="door_held_open",
                        track_ids=people_in_door,
                        description=f"Door geofence occupied for {door_open_duration_seconds:.1f} seconds"
                    ))
                    self.last_door_alert_frame = current_frame
        else:
            # Door is clear, reset timers
            self.door_open_since_frame = None
            self.last_door_alert_frame = None
        
        # GEOFENCE-BASED TAILGATING DETECTION
        # Check people currently in door geofence
        current_in_geofence = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if person.get('in_door_geofence', False) and 
               current_frame - person['last_seen_frame'] < (2.0 * self.fps)
        ]
        
        # Also check recent entrants to geofence
        recent_geofence_entrants = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if (person.get('geofence_entry_frame') and 
                current_frame - person['geofence_entry_frame'] < self.group_formation_time_frames)
        ]
        
        # Combine for comprehensive analysis
        all_relevant_dict = {}
        for tid, person in current_in_geofence:
            all_relevant_dict[tid] = person
        for tid, person in recent_geofence_entrants:
            all_relevant_dict[tid] = person
        
        all_relevant = list(all_relevant_dict.items())
        
        if len(all_relevant) >= 2:
            # Sort by geofence entry order
            all_relevant.sort(key=lambda x: x[1].get('geofence_entry_frame', x[1]['first_seen_frame']))
            
            # Check each pair for tailgating
            for i in range(1, len(all_relevant)):
                leader_tid, leader = all_relevant[i-1]
                follower_tid, follower = all_relevant[i]
                
                # Calculate frame gap for geofence entry
                leader_frame = leader.get('geofence_entry_frame', leader['first_seen_frame'])
                follower_frame = follower.get('geofence_entry_frame', follower['first_seen_frame'])
                frame_gap = follower_frame - leader_frame
                time_gap_seconds = frame_gap / self.fps
                
                # Only check if they're close enough in time
                if frame_gap <= self.tailgating_time_threshold_frames:
                    # Calculate current distance between them
                    if leader['center_history'] and follower['center_history']:
                        leader_pos = leader['center_history'][-1][:2]
                        follower_pos = follower['center_history'][-1][:2]
                        distance = self.calculate_distance(leader_pos, follower_pos)
                        
                        # Check if this meets tailgating criteria
                        distance_violation = distance <= self.tailgating_distance_threshold
                        
                        if distance_violation:
                            confidence = 0.8 if (frame_gap < self.fps and distance < 80.0) else 0.6
                            
                            detections.append(TailgateDetection(
                                is_tailgating=True,
                                confidence=confidence,
                                event_type="tailgating",
                                track_ids=[follower_tid],
                                description=f"Geofence tailgating: {time_gap_seconds:.1f}s gap, {distance:.0f}px from person {leader_tid}"
                            ))
        
        # Choose detection method based on mode for additional detection
        if self.mode == "assume_first_authorized":
            detections.extend(self.assume_first_authorized_detection())
        else:  # pure_proximity
            detections.extend(self.pure_proximity_detection())
        
        # Clean up old person data
        cleanup_frame_threshold = 15.0 * self.fps
        self.tailgate_persons = {
            tid: person for tid, person in self.tailgate_persons.items()
            if current_frame - person['last_seen_frame'] < cleanup_frame_threshold
        }
        
        # Clean up geofence tracking
        self.people_in_door_geofence = {
            tid for tid in self.people_in_door_geofence 
            if tid in self.tailgate_persons
        }
        
        return detections

    def assume_first_authorized_detection(self) -> List[TailgateDetection]:
        """
        Custom: Only authorize first entry after door closes. If more than one ID enters before door closes, flag as tailgating. If an ID appears inside geofence without crossing, flag as suspicious.
        """
        detections = []
        current_frame = self.frame_count
        current_ids = set(self.people_in_door_geofence)
        # Track current IDs in geofence with their overlap percentage
        current_ids_with_overlap = {}
        for tid in self.people_in_door_geofence:
            if tid in self.tailgate_persons:
                person = self.tailgate_persons[tid]
                if 'bbox' in person:
                    overlap = self.check_bbox_geofence_overlap(person['bbox'])
                    if overlap >= 0.75:  # Only consider IDs that are significantly inside
                        current_ids_with_overlap[tid] = overlap

        # If door was just closed, allow next entry to be authorized
        if not hasattr(self, 'door_was_closed'):
            self.reset_door_state()
            
        # Check for new entries
        for tid, overlap in current_ids_with_overlap.items():
            if self.authorized_id is None:
                # First entry after door closed
                self.authorized_id = tid
                detections.append(TailgateDetection(
                    is_tailgating=False,
                    confidence=0.9,
                    event_type="valid_entry",
                    track_ids=[tid],
                    description="Authorized entry after door closed"
                ))
            elif tid != self.authorized_id and tid not in self.unauthorized_ids:
                # Only flag tailgating if the person is significantly inside the geofence
                if overlap >= 0.75:
                    # Additional entry before door closed again
                    self.unauthorized_ids.add(tid)
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.95,
                        event_type="tailgating",
                    track_ids=[tid],
                    description=f"Tailgating: ID {tid} entered while door open (authorized: {self.authorized_id})"
                ))
        # Check for suspicious entry (appeared inside geofence without crossing)
        for tid in current_ids:
            person = self.tailgate_persons.get(tid)
            if (tid not in self.flagged_suspicious_entries and 
                person and person.get('geofence_entry_frame') == person.get('first_seen_frame')):
                # Entered geofence on first detection (teleport/side entry)
                self.flagged_suspicious_entries.add(tid)
                detections.append(TailgateDetection(
                    is_tailgating=True,
                    confidence=1.0,
                    event_type="suspicious_entry",
                    track_ids=[tid],
                    description=f"Suspicious entry: ID {tid} appeared inside geofence without crossing"
                ))
        return detections

    def pure_proximity_detection(self) -> List[TailgateDetection]:
        """
        Mode 2: Pure proximity-based detection using geofence without assuming authorization
        """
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
            # Group followers and leaders
            all_involved = set()
            for follower_id, leader_id, confidence in following_pairs:
                all_involved.add(follower_id)
                all_involved.add(leader_id)
            
            # Check for tight groupings within geofence
            tight_groups = []
            people_positions = {}
            
            for tid, person in recent_entrants:
                if person['center_history']:
                    people_positions[tid] = person['center_history'][-1][:2]
            
            # Find clusters of people in geofence
            processed = set()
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
            
            # Generate detections based on patterns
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
                            is_tailgating=True,
                            confidence=0.6,
                            event_type="suspicious_following",
                            track_ids=group,
                            description=f"Suspicious geofence following: {time_gap_seconds:.1f}s gap"
                        ))
        
        return detections

    def register_entry_line(self, tid):
        """
        Enhanced geofence-based entry line registration
        """
        ts = now_ts()
        if self.tailgate_persons.get(tid):
            cx, cy = self.tailgate_persons[tid]['center_history'][-1][:2]
        else:
            if self.positions[tid]:
                cx, cy = self.positions[tid][-1][:2]
            else:
                cx, cy = 0, 0
        
        self.tailgate_buffer.append((tid, ts, cx, cy))
        
        # Clean old entries
        window = self.cfg['tailgating'].get('time_window_sec', 5.0)
        while self.tailgate_buffer and (ts - self.tailgate_buffer[0][1] > window):
            self.tailgate_buffer.popleft()
        
        # Run enhanced geofence-based tailgating detection
        tailgate_detections = self.detect_enhanced_tailgating()
        
        # Return results in original format for backward compatibility
        if tailgate_detections:
            for detection in tailgate_detections:
                if tid in detection.track_ids and detection.is_tailgating:
                    return True, detection.track_ids
        
        # Fallback to simple logic
        tids = {x[0] for x in self.tailgate_buffer}
        if len(tids) >= 2:
            return True, list(tids)
        
        return False, []

    # Keep all existing methods (check_loitering, check_sudden, check_clustering, analyze)
    def check_loitering(self, tid):
        history = self.positions[tid]
        if len(history) < 2: return False
        duration = history[-1][2] - history[0][2]
        if duration < self.cfg['loiter']['time_seconds']:
            return False
        coords = np.array([[p[0],p[1]] for p in history])
        spread = np.linalg.norm(coords.max(axis=0) - coords.min(axis=0))
        if spread < self.cfg['loiter']['spatial_spread_px']:
            return True
        return False

    def check_sudden(self, tid):
        h = self.positions[tid]
        if len(h) < 3: return False
        x1,y1,t1 = h[-2]
        x2,y2,t2 = h[-1]
        dt = max(1e-6, t2 - t1)
        speed = np.hypot(x2-x1, y2-y1) / dt
        last = self.last_velocity.get(tid, 0.0)
        self.last_velocity[tid] = speed
        if speed > self.cfg['sudden_movement']['vel_threshold_px_per_sec'] and last < speed * 0.6:
            return True
        return False

    def check_clustering(self):
        pts = []
        tids = []
        ts = now_ts()
        for tid, hist in self.positions.items():
            if not hist: continue
            x,y,_ = hist[-1]
            pts.append((x,y))
            tids.append(tid)
        
        if len(pts) < self.cfg['clustering']['group_size']:
            return None
        
        pts = np.array(pts)
        n = len(pts)
        groups = []
        used = set()
        
        for i in range(n):
            if tids[i] in used: continue
            dists = np.linalg.norm(pts - pts[i], axis=1)
            close_idx = np.where(dists <= self.cfg['clustering']['radius_px'])[0]
            if len(close_idx) >= self.cfg['clustering']['group_size']:
                group = [tids[j] for j in close_idx]
                groups.append(group)
                used.update(group)
        
        events = []
        for g in groups:
            key = tuple(sorted(g))
            if key not in self.clustering_state:
                self.clustering_state[key] = ts
            else:
                if ts - self.clustering_state[key] >= self.cfg['clustering']['duration_sec']:
                    events.append(g)
        
        old_keys = list(self.clustering_state.keys())
        for k in old_keys:
            if not any(set(k).issubset(set(g)) for g in groups):
                del self.clustering_state[k]
        
        return events

    def analyze(self, tracked_objs):
        """Main analysis method with geofence-based tailgating detection"""
        self.update_tracks(tracked_objs)
        events = []
        
        # Existing behavior analysis
        for obj in tracked_objs:
            tid = obj["track_id"]

            if self.check_loitering(tid) and tid not in self.loiter_flags:
                ev = {"type": "loitering", "track_id": tid, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)
                self.loiter_flags.add(tid)

            if self.check_sudden(tid):
                ev = {"type": "sudden_movement", "track_id": tid, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)

        # Clustering analysis
        cluster_events = self.check_clustering()
        if cluster_events:
            for g in cluster_events:
                ev = {"type": "clustering", "members": g, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)

        # Geofence-based tailgating analysis
        tailgate_detections = self.detect_enhanced_tailgating()
        for detection in tailgate_detections:
            if detection.is_tailgating or self.mode == "assume_first_authorized":
                ev = {
                    "type": detection.event_type,
                    "track_ids" if len(detection.track_ids) > 1 else "track_id": detection.track_ids if len(detection.track_ids) > 1 else detection.track_ids[0] if detection.track_ids else None,
                    "confidence": detection.confidence,
                    "description": detection.description,
                    "ts": now_ts()
                }
                dump_event(ev)
                events.append(ev)

        return events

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
        return {
            'people_in_door_geofence': list(self.people_in_door_geofence),
            'door_open_since_frame': self.door_open_since_frame,
            'door_open_duration_seconds': (
                (self.frame_count - self.door_open_since_frame) / self.fps 
                if self.door_open_since_frame else 0
            ),
            'geofence_defined': self.door_geofence is not None and self.door_geofence.points is not None,
            'total_tracked_people': len(self.tailgate_persons)
        }


# Enhanced configuration functions for geofence-based detection
def get_geofence_assume_first_config():
    """Configuration optimized for geofence-based assume_first_authorized mode"""
    return {
        'tailgating': {
            'distance_threshold': 120.0,         # Distance between people for tailgating
            'time_threshold': 2.0,               # Time window for tailgating detection
            'following_distance': 150.0,         # Distance for following detection
            'group_formation_time': 4.0,         # Time window for group formation
            'suspicious_gap': 1.5,               # Suspicious timing gap
            'authorized_timeout': 6.0,           # How long authorization lasts
            'door_open_timeout': 10.0,           # When to start door held open alerts
            'door_alert_interval': 10.0,         # Interval between door alerts
            'time_window_sec': 5.0               # General time window for detection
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
            'distance_threshold': 100.0,         # Stricter distance for geofence
            'time_threshold': 1.5,               # Stricter timing
            'following_distance': 120.0,         # Tighter following detection in geofence
            'group_formation_time': 3.0,         # Shorter group window
            'suspicious_gap': 1.0,               # More sensitive to timing
            'door_open_timeout': 8.0,            # When to start door alerts
            'door_alert_interval': 10.0,         # Interval between door alerts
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

# Example usage with geofence integration
if __name__ == "__main__":
    import cv2
    
    # Option 1: Create geofence interactively
    cfg1 = get_geofence_assume_first_config()
    behavior_manager1 = BehaviorManager(
        cfg1, 
        fps=30, 
        mode="assume_first_authorized",
        video_source=0,  # Webcam for interactive creation
        frame_width=640, 
        frame_height=480
    )
    
    # Option 2: Use pre-defined geofence points
    door_points = [(100, 200), (300, 200), (300, 400), (100, 400)]  # Rectangle
    cfg2 = get_geofence_pure_proximity_config()
    behavior_manager2 = BehaviorManager(
        cfg2,
        fps=30,
        mode="pure_proximity",
        door_geofence_points=door_points,
        frame_width=640,
        frame_height=480
    )
    # Assume first authorized with pre-defined geofence you can modify mode once we integrate hardware for access logs simulation
    cfg3 = get_geofence_assume_first_config()
    behavior_manager3 = BehaviorManager(cfg3, fps=30, mode="assume_first_authorized",video_source=0)
   
    
    print("Geofence-based BehaviorManager examples initialized!")
    print("Status:", behavior_manager2.get_geofence_status())