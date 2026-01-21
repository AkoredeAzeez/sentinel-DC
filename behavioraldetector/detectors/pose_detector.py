"""
PoseAnalysisDetector - integrates pose keypoints into BehaviorManager.
Updated to use AdvancedGaitAnalyzer with clean 4-category system.

FIXED VERSION - Maps clean categories to EventTypes:
- Gait: normal/suspicious/criminal/emergency -> EventTypes
- Pose: neutral/suspicious/emergency/coordinated -> EventTypes  
- Group: neutral/suspicious/coordinated -> EventTypes
"""
from collections import defaultdict, deque
from typing import Dict, Any, List
import time
import numpy as np

from .base_detector import BaseDetector, DetectionEvent, EventType
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer


class PoseAnalysisDetector(BaseDetector):
    """
    Detector that analyzes pose keypoints for behavioral patterns.
    Uses clean 4-category system for classification.
    """
    
    def __init__(self, config: Dict[str, Any], timer):
        super().__init__(config, timer)
        self.cfg = config.get('pose', {})
        
        # History tracking
        history_len = self.cfg.get('history_length', 90)
        self.pose_history = defaultdict(lambda: deque(maxlen=history_len))
        
        # Initialize analyzer
        self.gait_analyzer = AdvancedGaitAnalyzer(self.cfg)
        
        # Clean category to EventType mappings
        self.gait_category_to_event = {
            'normal': 'normal_behavior',
            'suspicious': 'suspicious_behavior',
            'criminal': 'criminal_behavior',
            'emergency': 'person_in_distress'
        }
        
        self.pose_category_to_event = {
            'neutral': 'normal_behavior',
            'suspicious': 'suspicious_behavior',
            'emergency': 'person_in_distress',
            'coordinated': 'group_coordination'
        }
        
        self.group_category_to_event = {
            'neutral': 'normal_behavior',
            'suspicious': 'suspicious_behavior',
            'coordinated': 'group_coordination'
        }
        
        # Thresholds for event generation
        self.confidence_threshold = self.cfg.get('confidence_threshold', 0.6)
        self.min_gait_frames = self.cfg.get('min_gait_frames', 15)
        
        # Alert cooldowns to prevent spam
        self.last_alert_time = defaultdict(lambda: 0.0)
        self.alert_cooldown = self.cfg.get('alert_cooldown', 2.0)
        
        # Frame counter
        self.current_frame = 0

    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Analyze tracked objects for behavioral anomalies.
        
        Args:
            tracked_objects: List of dicts with 'track_id', 'pose_keypoints', 'bbox', etc.
        
        Returns:
            List of DetectionEvent objects
        """
        events = []
        self.current_frame += 1
        
        # Filter to humans only
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        # Collect valid tracks
        valid_tracks = {}
        for obj in human_objects:
            tid = obj.get('track_id')
            kpts = obj.get('pose_keypoints')
            bbox = obj.get('bbox')
            
            if tid is None or kpts is None:
                continue
            
            # Validate keypoints
            k = np.asarray(kpts)
            if k.size == 0 or k.shape[0] != 17:
                continue
            
            # Store in history
            self.pose_history[tid].append({
                'keypoints': k,
                'bbox': bbox,
                'frame_num': self.current_frame
            })
            
            # Update analyzer history
            self.gait_analyzer.update_track_history(tid, k, bbox=bbox, frame_num=self.current_frame)
            
            valid_tracks[tid] = obj
        
        # 1. INDIVIDUAL GAIT ANALYSIS
        gait_events = self._analyze_individual_gait(valid_tracks)
        events.extend(gait_events)
        
        # 2. INDIVIDUAL POSE ANALYSIS
        pose_events = self._analyze_individual_pose(valid_tracks)
        events.extend(pose_events)
        
        # 3. GROUP BEHAVIOR ANALYSIS
        if len(valid_tracks) >= 2:
            group_events = self._analyze_group_behavior(valid_tracks)
            events.extend(group_events)
        
        return events
    
    def _analyze_individual_gait(self, valid_tracks: Dict[int, Dict]) -> List[DetectionEvent]:
        """Analyze gait patterns for each individual."""
        events = []
        
        for tid, obj in valid_tracks.items():
            # Check if enough history
            if len(self.pose_history[tid]) < self.min_gait_frames:
                continue
            
            # Check cooldown
            if time.time() - self.last_alert_time[(tid, 'gait')] < self.alert_cooldown:
                continue
            
            # Analyze gait
            gait_result = self.gait_analyzer.analyze_gait(tid, list(self.pose_history[tid]))
            
            category = gait_result.get('category', 'normal')
            confidence = gait_result.get('confidence', 0.0)
            description = gait_result.get('description', '')
            behaviors = gait_result.get('behaviors', [])
            
            # Only emit event if confidence meets threshold and not normal
            if confidence >= self.confidence_threshold and category != 'normal':
                event_type = self.gait_category_to_event.get(category, 'suspicious_behavior')
                
                # Debug print for emergency events
                if category == 'emergency':
                    print(f"[FALL DETECTED] Track {tid}: {description} (conf: {confidence:.3f})")
                
                events.append(DetectionEvent(
                    event_type=event_type,
                    confidence=confidence,
                    track_ids=[tid],
                    description=description,
                    timestamp=time.time(),
                    metadata={
                        'category': category,
                        'behaviors': behaviors,
                        'metrics': gait_result.get('metrics', {}),
                        'frame_num': self.current_frame,
                        'analysis_type': 'gait'
                    }
                ))
                
                self.last_alert_time[(tid, 'gait')] = time.time()
                
                if self.cfg.get('debug', False):
                    print(f"[PoseAnalysisDetector][GAIT] {category} for tid={tid} "
                          f"conf={confidence:.3f} behaviors={behaviors}")
        
        return events
    
    def _analyze_individual_pose(self, valid_tracks: Dict[int, Dict]) -> List[DetectionEvent]:
        """Analyze current pose for each individual."""
        events = []
        
        for tid, obj in valid_tracks.items():
            kpts = np.asarray(obj.get('pose_keypoints'))
            
            # Check cooldown
            if time.time() - self.last_alert_time[(tid, 'pose')] < self.alert_cooldown:
                continue
            
            # Analyze pose
            pose_result = self.gait_analyzer.analyze_pose(kpts, self.current_frame)
            
            category = pose_result.get('category', 'neutral')
            confidence = pose_result.get('confidence', 0.0)
            description = pose_result.get('description', '')
            indicators = pose_result.get('indicators', [])
            
            # Only emit event if confidence meets threshold and not neutral
            if confidence >= self.confidence_threshold and category != 'neutral':
                event_type = self.pose_category_to_event.get(category, 'suspicious_behavior')
                
                events.append(DetectionEvent(
                    event_type=event_type,
                    confidence=confidence,
                    track_ids=[tid],
                    description=description,
                    timestamp=time.time(),
                    metadata={
                        'category': category,
                        'indicators': indicators,
                        'frame_num': self.current_frame,
                        'analysis_type': 'pose'
                    }
                ))
                
                self.last_alert_time[(tid, 'pose')] = time.time()
                
                if self.cfg.get('debug', False):
                    print(f"[PoseAnalysisDetector][POSE] {category} for tid={tid} "
                          f"conf={confidence:.3f} indicators={indicators}")
        
        return events
    
    def _analyze_group_behavior(self, valid_tracks: Dict[int, Dict]) -> List[DetectionEvent]:
        """Analyze group coordination patterns."""
        events = []
        
        # Check cooldown
        if time.time() - self.last_alert_time[('group', 'all')] < self.alert_cooldown:
            return events
        
        # Prepare tracks dict
        tracks_dict = {}
        for tid, obj in valid_tracks.items():
            tracks_dict[tid] = {
                'keypoints': np.asarray(obj.get('pose_keypoints')),
                'bbox': obj.get('bbox'),
                'position': self._get_position_from_bbox(obj.get('bbox'))
            }
        
        # Analyze group
        group_result = self.gait_analyzer.analyze_group_behavior(tracks_dict)
        
        category = group_result.get('category', 'neutral')
        confidence = group_result.get('confidence', 0.0)
        description = group_result.get('description', '')
        behaviors = group_result.get('behaviors', [])
        
        # Only emit event if confidence meets threshold and not neutral
        if confidence >= self.confidence_threshold and category != 'neutral':
            event_type = self.group_category_to_event.get(category, 'group_coordination')
            
            # Get all track IDs
            group_track_ids = list(valid_tracks.keys())
            
            events.append(DetectionEvent(
                event_type=event_type,
                confidence=confidence,
                track_ids=group_track_ids,
                description=description,
                timestamp=time.time(),
                metadata={
                    'category': category,
                    'behaviors': behaviors,
                    'group_size': group_result.get('group_size', len(group_track_ids)),
                    'frame_num': self.current_frame,
                    'analysis_type': 'group'
                }
            ))
            
            self.last_alert_time[('group', 'all')] = time.time()
            
            if self.cfg.get('debug', False):
                print(f"[PoseAnalysisDetector][GROUP] {category} for tracks={group_track_ids} "
                      f"conf={confidence:.3f} behaviors={behaviors}")
        
        return events
    
    def _get_position_from_bbox(self, bbox) -> List[float]:
        """Extract center position from bounding box."""
        if bbox is None:
            return [0, 0]
        x, y, w, h = bbox
        return [x + w/2, y + h/2]
    
    def reset_history(self, track_id: int = None):
        """Clear history for specific track or all tracks."""
        if track_id is not None:
            if track_id in self.pose_history:
                self.pose_history[track_id].clear()
            # Clear alert cooldowns
            keys_to_delete = [k for k in self.last_alert_time.keys() 
                            if isinstance(k, tuple) and k[0] == track_id]
            for key in keys_to_delete:
                del self.last_alert_time[key]
        else:
            self.pose_history.clear()
            self.last_alert_time.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return current detector statistics."""
        return {
            'tracked_persons': len(self.pose_history),
            'current_frame': self.current_frame,
            'histories_with_sufficient_data': sum(
                1 for hist in self.pose_history.values() 
                if len(hist) >= self.min_gait_frames
            ),
            'active_cooldowns': len(self.last_alert_time)
        }
    
    # ==================== BACKWARD COMPATIBILITY ====================
    
    def get_behavior_details(self, event: DetectionEvent) -> Dict[str, Any]:
        """
        Extract detailed behavior information from event metadata.
        Provides backward compatibility with old behavior parsing code.
        
        Returns:
            {
                'category': str,  # clean category (normal/suspicious/criminal/emergency)
                'behaviors': List[str],  # specific behaviors detected
                'metrics': Dict[str, float],  # optional metrics
                'confidence': float
            }
        """
        metadata = event.metadata or {}
        
        return {
            'category': metadata.get('category', 'unknown'),
            'behaviors': metadata.get('behaviors', metadata.get('indicators', [])),
            'metrics': metadata.get('metrics', {}),
            'confidence': event.confidence,
            'analysis_type': metadata.get('analysis_type', 'unknown')
        }
    
    def map_legacy_behavior_name(self, behavior: str) -> str:
        """
        Map new behavior names to legacy names for backward compatibility.
        
        Example:
            'stop_start' -> 'stop_start' (unchanged)
            'erratic_path' -> 'zigzag' (legacy name)
        """
        legacy_mapping = {
            # Most behaviors stay the same
            'stop_start': 'stop_start',
            'erratic_path': 'erratic_path',
            'hesitant': 'hesitant',
            'sneak_gait': 'sneak_gait',
            'loop_gait': 'loop_gait',
            'stalking_pattern': 'stalking',
            'stumbling': 'stumbling',
            'running_glancing_back': 'running_glancing_back',
            'sudden_sprint': 'sudden_sprint',
            'dragging_gait': 'dragging',
            
            # Pose indicators
            'face_concealed': 'face_concealed',
            'hands_hidden': 'hands_hidden',
            'crouching': 'crouching',
            'aggressive_stance': 'aggressive',
            'arms_raised': 'arms_raised',
            'distress': 'distress',
            'lying_motionless': 'lying_motionless',
            'crawling': 'crawling',
            'phone_use': 'phone_use',
            
            # Group behaviors
            'tight_coordinated_formation': 'tight_formation',
            'surrounding_formation': 'circle_formation',
            'blocking_formation': 'blocking',
            'decoy_pattern': 'decoy'
        }
        
        return legacy_mapping.get(behavior, behavior)