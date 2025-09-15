import numpy as np
from collections import deque, defaultdict
from utils import now_ts, dump_event
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum

class EventType(Enum):
    VALID_ENTRY = "valid_entry"
    TAILGATING = "tailgating"
    GROUP_TAILGATING = "group_tailgating"
    DOOR_HELD_OPEN = "door_held_open"
    FORCED_ENTRY = "forced_entry"
    CARD_REJECTED_ENTRY = "card_rejected_entry"
    CLUSTERING = "clustering"
    SYSTEM_ANOMALY = "system_anomaly"
    FALSE_SWIPE = "false_swipe"

@dataclass
class TailgateDetection:
    """Enhanced detection result for tailgating"""
    is_tailgating: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str
    card_associated: bool = False

@dataclass
class CardSwipeEvent:
    card_id: str
    timestamp: float
    is_valid: bool
    track_id: Optional[int] = None
    used: bool = False

class BehaviorManager:
    def __init__(self, cfg, fps):
        self.cfg = cfg
        self.fps = fps
        
        # Existing behavior tracking
        self.positions = defaultdict(lambda: deque(maxlen=300))  # list of (x_center,y_center,ts)
        self.last_velocity = {}
        self.loiter_flags = set()
        self.clustering_state = {}  # track groupings start times
        
        # ENHANCED TAILGATING DETECTION
        self.tailgate_buffer = deque()  # store (track_id, ts, x,y)
        self.card_swipes = []  # Enhanced card swipe tracking
        self.tailgate_persons = {}  # track_id -> person data for tailgating
        self.door_threshold_y = cfg.get('tailgating', {}).get('door_threshold_y', 300)
        self.entry_zone_width = cfg.get('tailgating', {}).get('entry_zone_width', 200)
        self.max_card_person_delay = cfg.get('tailgating', {}).get('max_card_person_delay', 3.0)
        self.tailgating_distance_threshold = cfg.get('tailgating', {}).get('distance_threshold', 100.0)
        self.tailgating_time_threshold = cfg.get('tailgating', {}).get('time_threshold', 1.5)
        self.door_open_since = None
        self.door_open_timeout = cfg.get('tailgating', {}).get('door_open_timeout', 10.0)
        
        # Person proximity tracking for clustering analysis
        self.person_proximity_history = defaultdict(list)
        self.clustering_time_threshold = cfg.get('clustering', {}).get('time_threshold', 120.0)

    def center_from_tlbr(self, tlbr):
        # tlbr assumed [top,left,bottom,right] or [y1,x1,y2,x2]
        y1,x1,y2,x2 = tlbr
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        return cx, cy

    def update_tracks(self, tracked_objs):
        ts = now_ts()
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.positions[tid].append((cx, cy, ts))
            
            # Update tailgating person tracking
            self.update_tailgate_person(tid, cx, cy, ts, tlbr)

    def update_tailgate_person(self, track_id, cx, cy, ts, tlbr):
        """Update person data for enhanced tailgating detection"""
        if track_id not in self.tailgate_persons:
            self.tailgate_persons[track_id] = {
                'first_seen': ts,
                'last_seen': ts,
                'center_history': [(cx, cy, ts)],
                'crossed_threshold': False,
                'associated_card': None,
                'entry_authorized': False,
                'is_entering': False,
                'velocity': (0.0, 0.0),
                'bbox': tlbr
            }
        else:
            person = self.tailgate_persons[track_id]
            person['last_seen'] = ts
            person['center_history'].append((cx, cy, ts))
            if len(person['center_history']) > 10:  # Keep last 10 positions
                person['center_history'].pop(0)
            
            # Calculate velocity
            if len(person['center_history']) >= 2:
                prev_x, prev_y, prev_ts = person['center_history'][-2]
                dt = max(0.001, ts - prev_ts)
                person['velocity'] = ((cx - prev_x) / dt, (cy - prev_y) / dt)
            
            # Check threshold crossing
            if not person['crossed_threshold'] and cy > self.door_threshold_y:
                person['crossed_threshold'] = True
                person['is_entering'] = person['velocity'][1] > 0  # Moving down is entering
            
            person['bbox'] = tlbr

    def add_card_swipe(self, card_id: str, is_valid: bool, timestamp: Optional[float] = None):
        """Add a card swipe event for tailgating analysis"""
        if timestamp is None:
            timestamp = now_ts()
        
        swipe = CardSwipeEvent(
            card_id=card_id,
            timestamp=timestamp,
            is_valid=is_valid
        )
        self.card_swipes.append(swipe)
        
        # Clean old swipes (keep last 30 seconds)
        current_time = now_ts()
        self.card_swipes = [s for s in self.card_swipes 
                           if current_time - s.timestamp < 30]

    def associate_card_with_person(self, card_swipe: CardSwipeEvent) -> Optional[int]:
        """Associate card swipe with person based on timing"""
        current_time = now_ts()
        
        candidates = []
        for track_id, person in self.tailgate_persons.items():
            time_diff = abs(person['last_seen'] - card_swipe.timestamp)
            if (time_diff <= self.max_card_person_delay and 
                person['crossed_threshold'] and 
                person['associated_card'] is None):
                candidates.append((track_id, time_diff))
        
        if not candidates:
            return None
        
        # Return person with smallest time difference
        candidates.sort(key=lambda x: x[1])
        best_track_id = candidates[0][0]
        
        # Associate
        self.tailgate_persons[best_track_id]['associated_card'] = card_swipe.card_id
        self.tailgate_persons[best_track_id]['entry_authorized'] = card_swipe.is_valid
        card_swipe.track_id = best_track_id
        card_swipe.used = True
        
        return best_track_id

    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def detect_enhanced_tailgating(self) -> List[TailgateDetection]:
        """Enhanced tailgating detection with comprehensive scenario coverage"""
        detections = []
        current_time = now_ts()
        
        # Get recent card swipes
        recent_swipes = [swipe for swipe in self.card_swipes 
                        if current_time - swipe.timestamp < self.max_card_person_delay]
        
        # Get people who crossed threshold recently
        threshold_crossers = [
            (tid, person) for tid, person in self.tailgate_persons.items()
            if (person['crossed_threshold'] and 
                person['is_entering'] and 
                current_time - person['last_seen'] < 5.0)  # Recent crossers
        ]
        
        if not threshold_crossers:
            return detections
        
        entering_people = threshold_crossers
        
        # Scenario 1: Single valid entry
        if len(entering_people) == 1 and len(recent_swipes) == 1:
            tid, person = entering_people[0]
            swipe = recent_swipes[0]
            if swipe.is_valid and self.associate_card_with_person(swipe):
                detections.append(TailgateDetection(
                    is_tailgating=False,
                    confidence=0.95,
                    event_type="valid_entry",
                    track_ids=[tid],
                    description="Valid single person entry",
                    card_associated=True
                ))
        
        # Scenarios 2-9: Multiple people scenarios
        elif len(entering_people) > 1:
            valid_swipes = [s for s in recent_swipes if s.is_valid and not s.used]
            
            if len(valid_swipes) < len(entering_people):
                # Not enough valid cards - TAILGATING DETECTED
                authorized_count = len(valid_swipes)
                unauthorized_count = len(entering_people) - authorized_count
                
                # Associate available cards
                for swipe in valid_swipes:
                    self.associate_card_with_person(swipe)
                
                # Check for close following (proximity-based tailgating)
                close_followers = []
                people_list = [person for _, person in entering_people]
                
                for i in range(len(people_list)):
                    for j in range(i + 1, len(people_list)):
                        person_a = people_list[i]
                        person_b = people_list[j]
                        
                        if person_a['center_history'] and person_b['center_history']:
                            center_a = person_a['center_history'][-1][:2]
                            center_b = person_b['center_history'][-1][:2]
                            distance = self.calculate_distance(center_a, center_b)
                            
                            time_gap = abs(person_a['last_seen'] - person_b['last_seen'])
                            
                            if (distance < self.tailgating_distance_threshold and 
                                time_gap < self.tailgating_time_threshold):
                                if not person_a.get('entry_authorized', False):
                                    close_followers.append(entering_people[i][0])
                                if not person_b.get('entry_authorized', False):
                                    close_followers.append(entering_people[j][0])
                
                event_type = "group_tailgating" if unauthorized_count > 1 else "tailgating"
                confidence = 0.9 if close_followers else 0.7
                
                detections.append(TailgateDetection(
                    is_tailgating=True,
                    confidence=confidence,
                    event_type=event_type,
                    track_ids=[tid for tid, _ in entering_people],
                    description=f"Tailgating: {len(entering_people)} people entered with only {authorized_count} valid cards"
                ))
        
        # Card rejected but person enters
        rejected_swipes = [s for s in recent_swipes if not s.is_valid]
        if rejected_swipes and entering_people:
            for tid, person in entering_people:
                if not person.get('entry_authorized', False):
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.85,
                        event_type="card_rejected_entry",
                        track_ids=[tid],
                        description="Person entered after card rejection"
                    ))
        
        # False swipe detection (card without person)
        for swipe in recent_swipes:
            if not swipe.used and swipe.track_id is None:
                if self.associate_card_with_person(swipe) is None:
                    detections.append(TailgateDetection(
                        is_tailgating=True,
                        confidence=0.6,
                        event_type="false_swipe",
                        track_ids=[],
                        description="Card swipe detected without corresponding person"
                    ))
        
        # Door held open detection
        if len(threshold_crossers) > 0:
            if self.door_open_since is None:
                self.door_open_since = current_time
            elif current_time - self.door_open_since > self.door_open_timeout:
                detections.append(TailgateDetection(
                    is_tailgating=True,
                    confidence=0.7,
                    event_type="door_held_open",
                    track_ids=[tid for tid, _ in threshold_crossers],
                    description=f"Door held open for {current_time - self.door_open_since:.1f} seconds"
                ))
        else:
            self.door_open_since = None
        
        # Clean up old person data
        self.tailgate_persons = {
            tid: person for tid, person in self.tailgate_persons.items()
            if current_time - person['last_seen'] < 10.0
        }
        
        return detections

    # EXISTING METHODS (unchanged)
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

    # ENHANCED TAILGATING (replaces simple register_entry_line)
    def register_entry_line(self, tid):
        """
        Enhanced version of entry line registration with comprehensive tailgating detection
        This replaces the simple rule-based approach
        """
        # Add to buffer for backward compatibility
        ts = now_ts()
        if self.tailgate_persons.get(tid):
            cx, cy = self.tailgate_persons[tid]['center_history'][-1][:2]
        else:
            # Fallback if person not in enhanced tracking
            if self.positions[tid]:
                cx, cy = self.positions[tid][-1][:2]
            else:
                cx, cy = 0, 0
        
        self.tailgate_buffer.append((tid, ts, cx, cy))
        
        # Clean old entries
        window = self.cfg['tailgating']['time_window_sec']
        while self.tailgate_buffer and (ts - self.tailgate_buffer[0][1] > window):
            self.tailgate_buffer.popleft()
        
        # Run enhanced tailgating detection
        tailgate_detections = self.detect_enhanced_tailgating()
        
        # Return results in original format for backward compatibility
        if tailgate_detections:
            # Find if this track_id is involved in any tailgating
            for detection in tailgate_detections:
                if tid in detection.track_ids and detection.is_tailgating:
                    return True, detection.track_ids
        
        # Fallback to simple logic if no enhanced detection
        tids = {x[0] for x in self.tailgate_buffer}
        if len(tids) >= 2:
            return True, list(tids)
        
        return False, []

    def check_clustering(self):
        # Enhanced clustering with time-based analysis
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
        
        # Enhanced clustering analysis with proximity history
        events = []
        for g in groups:
            key = tuple(sorted(g))
            if key not in self.clustering_state:
                self.clustering_state[key] = ts
            else:
                if ts - self.clustering_state[key] >= self.cfg['clustering']['duration_sec']:
                    events.append(g)
            
            # Track proximity history for advanced analysis
            if len(g) >= 2:
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        pair_key = tuple(sorted([g[i], g[j]]))
                        if pair_key in self.person_proximity_history:
                            distance = np.linalg.norm(pts[tids.index(g[i])] - pts[tids.index(g[j])])
                            self.person_proximity_history[pair_key].append((ts, distance))
                            
                            # Keep only recent history
                            self.person_proximity_history[pair_key] = [
                                (t, d) for t, d in self.person_proximity_history[pair_key]
                                if ts - t < self.clustering_time_threshold + 10
                            ]
        
        # cleanup groups that dispersed
        old_keys = list(self.clustering_state.keys())
        for k in old_keys:
            if not any(set(k).issubset(set(g)) for g in groups):
                del self.clustering_state[k]
        
        return events

    def analyze(self, tracked_objs):
        """Main analysis method - enhanced with advanced tailgating detection"""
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

        # Enhanced clustering analysis
        cluster_events = self.check_clustering()
        if cluster_events:
            for g in cluster_events:
                ev = {"type": "clustering", "members": g, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)

        # Enhanced tailgating analysis (automatic detection)
        tailgate_detections = self.detect_enhanced_tailgating()
        for detection in tailgate_detections:
            if detection.is_tailgating:  # Only report actual tailgating events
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

    # Utility method for external card reader integration
    def handle_card_event(self, card_id: str, is_valid: bool):
        """Handle card swipe events from external card reader"""
        self.add_card_swipe(card_id, is_valid)
        
        # Immediately check for tailgating after card event
        detections = self.detect_enhanced_tailgating()
        events = []
        
        for detection in detections:
            ev = {
                "type": detection.event_type,
                "track_ids" if len(detection.track_ids) > 1 else "track_id": detection.track_ids if len(detection.track_ids) > 1 else detection.track_ids[0] if detection.track_ids else None,
                "confidence": detection.confidence,
                "description": detection.description,
                "card_id": card_id,
                "ts": now_ts()
            }
            dump_event(ev)
            events.append(ev)
        
        return events