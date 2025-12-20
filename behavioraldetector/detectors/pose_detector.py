#pose_detector.py

"""
PoseAnalysisDetector - integrates pose keypoints into BehaviorManager.
Updated to use AdvancedGaitAnalyzer with comprehensive behavioral detection.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List
import time
import numpy as np

from .base_detector import BaseDetector, DetectionEvent, EventType
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer


class PoseAnalysisDetector(BaseDetector):
    """
    Detector that analyzes pose keypoints for:
    - Individual gait anomalies (stop-start, erratic path, sneak gait, etc.)
    - Threatening poses (aggressive stance, arms raised, face concealment)
    - Group coordination behaviors (tight formation, stalking, surrounding)
    """
    
    def __init__(self, config: Dict[str, Any], timer):
        super().__init__(config, timer)
        self.cfg = config.get('pose', {})
        
        # History tracking (now frame-based instead of time-based)
        history_len = self.cfg.get('history_length', 90)  # frames
        self.pose_history = defaultdict(lambda: deque(maxlen=history_len))
        
        # Initialize advanced analyzer
        self.gait_analyzer = AdvancedGaitAnalyzer(self.cfg)

        # Normalization mapping: analyzer labels -> micro-gait keys used by fusion
        self._behavior_normalize_map = {
            # Category A
            'stop-start': 'stop_start',
            'stop_start': 'stop_start',
            'stop start': 'stop_start',
            'erratic_path': 'erratic_path',
            'zigzag': 'zigzag',
            'wide_legged': 'wide_legged',
            'wide-legged': 'wide_legged',
            'stiff_steps': 'stiff_steps',
            'hesitant': 'hesitant',
            'camera_avoidance': 'camera_avoidance',
            'avoid_camera': 'camera_avoidance',

            # Category B
            'stalking': 'stalking',
            'stalking_pattern': 'stalking_pattern',
            'loop': 'loop_gait',
            'loop_gait': 'loop_gait',
            'tight_formation': 'tight_coordinated_formation',
            'tight_coordinated_formation': 'tight_coordinated_formation',
            'sneak': 'sneak_gait',
            'sneak_gait': 'sneak_gait',
            'decoy': 'decoy_gait',
            'decoy_gait': 'decoy_gait',

            # Category C
            'stumbling': 'stumbling',
            'unstable': 'stumbling',
            'running_glancing_back': 'running_glancing_back',
            'running-glancing-back': 'running_glancing_back',
            'sudden_sprint': 'sudden_sprint',
            'sudden-sprint': 'sudden_sprint',
            'dragging': 'dragging_gait',
            'dragging_gait': 'dragging_gait',
            
            # Generic fallbacks
            'loitering': 'loitering',
            'suspicious': 'suspicious',
            'aggressive': 'aggressive_behavior'
        }
        
        # Thresholds for event generation
        self.gait_threshold = self.cfg.get('gait_anomaly_threshold', 0.6)
        self.pose_threat_threshold = self.cfg.get('pose_threat_threshold', 0.7)
        self.group_coordination_threshold = self.cfg.get('group_coordination_threshold', 0.5)
        
        # Minimum frames required for gait analysis
        self.min_gait_frames = self.cfg.get('min_gait_frames', 15)
        
        # Track last alert times to prevent spam
        self.last_alert_time = defaultdict(lambda: 0.0)
        self.alert_cooldown = self.cfg.get('alert_cooldown', 2.0)  # seconds
        
        # Frame counter for frame-based tracking
        self.current_frame = 0

    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Analyze tracked objects for behavioral anomalies.
        
        Args:
            tracked_objects: List of dicts with 'track_id', 'pose_keypoints', 'bbox', etc.
        
        Returns:
            List of DetectionEvent objects for suspicious behaviors
        """
        events = []
        self.current_frame += 1
        
        # Filter to only analyze humans (class 0)
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        # Collect all valid tracks with keypoints
        valid_tracks = {}
        for obj in human_objects:
            tid = obj.get('track_id')
            kpts = obj.get('pose_keypoints')
            bbox = obj.get('bbox')
            
            if tid is None or kpts is None:
                continue
            
            # Normalize keypoints to (17, 3) if needed
            k = np.asarray(kpts)
            if k.size == 0 or k.shape[0] != 17:
                continue
            
            # Store in history
            entry = {
                'keypoints': k,
                'bbox': bbox,
                'frame_num': self.current_frame
            }
            self.pose_history[tid].append(entry)
            # Update analyzer's per-track histories (temporal features)
            try:
                self.gait_analyzer.update_track_history(tid, k, bbox=bbox, frame_num=self.current_frame)
            except Exception:
                pass
            valid_tracks[tid] = obj
        
        # 1. INDIVIDUAL GAIT ANALYSIS
        for tid, obj in valid_tracks.items():
            # Only analyze if we have enough history
            if len(self.pose_history[tid]) < self.min_gait_frames:
                continue
            
            # Check cooldown to prevent spam
            if time.time() - self.last_alert_time[(tid, 'gait')] < self.alert_cooldown:
                continue
            
            # Analyze gait pattern over time
            gait_res = self.gait_analyzer.analyze_gait(tid, list(self.pose_history[tid]))

            if gait_res.get('anomaly_score', 0) > self.gait_threshold:
                gait_type = gait_res.get('gait_type', 'anomalous')
                behaviors = gait_res.get('behaviors', [])

                # Normalize behaviors and gait_type into micro-gait keys expected by fusion
                def _norm_label(lbl):
                    if not isinstance(lbl, str):
                        return None
                    key = lbl.strip().lower().replace(' ', '_')
                    return self._behavior_normalize_map.get(key, key)

                normalized_behaviors = []
                if isinstance(behaviors, list):
                    for b in behaviors:
                        nb = _norm_label(b)
                        if nb:
                            normalized_behaviors.append(nb)
                else:
                    nb = _norm_label(behaviors)
                    if nb:
                        normalized_behaviors.append(nb)

                normalized_gait_type = _norm_label(gait_type)

                # Map gait types to event types (keep existing mapping but allow more keys)
                event_type_map = {
                    'criminal_evasive': 'criminal_behavior',
                    'suspicious_loitering': 'loitering',
                    'evasive_surveillance': 'evasive_behavior',
                    'suspicious_hesitant': 'suspicious_behavior',
                    'suspicious_concealment': 'suspicious_behavior',
                    'injured_or_carrying': 'abnormal_gait',
                    # map some normalized gait types
                    'sneak_gait': 'criminal_behavior',
                    'stalking_pattern': 'stalking_behavior',
                    'decoy_gait': 'suspicious_behavior',
                    'dragging_gait': 'person_in_distress',
                    'running_glancing_back': 'suspicious_behavior',
                    'sudden_sprint': 'sudden_movement',
                    'camera_avoidance': 'suspicious_behavior',
                    'tight_coordinated_formation': 'group_coordination',
                    'loop_gait': 'loitering'
                }

                event_type = event_type_map.get(normalized_gait_type or gait_type, 'abnormal_gait')

                events.append(DetectionEvent(
                    event_type=event_type,
                    confidence=gait_res.get('anomaly_score', 0.0),
                    track_ids=[tid],
                    description=f"{(gait_type or '').replace('_', ' ').title()}: {', '.join(behaviors if isinstance(behaviors, list) else [behaviors])}",
                    timestamp=time.time(),
                    metadata={
                        'gait_type': normalized_gait_type,
                        'raw_gait_type': gait_type,
                        'behaviors': normalized_behaviors,
                        'raw_behaviors': behaviors,
                        'metrics': gait_res.get('metrics', {}),
                        'frame_num': self.current_frame
                    }
                ))
                try:
                    print(f"[PoseAnalysisDetector][GAIT] emitted {event_type} for tid={tid} score={gait_res.get('anomaly_score',0):.3f}")
                except Exception:
                    pass
                
                self.last_alert_time[(tid, 'gait')] = time.time()
        
        # 2. INDIVIDUAL POSE/STANCE ANALYSIS (current frame)
        for tid, obj in valid_tracks.items():
            kpts = np.asarray(obj.get('pose_keypoints'))
            
            # Check cooldown
            if time.time() - self.last_alert_time[(tid, 'pose')] < self.alert_cooldown:
                continue
            
            # Analyze current pose
            pose_res = self.gait_analyzer.analyze_pose(kpts, self.current_frame)
            
            if pose_res.get('threat_level', 0) > self.pose_threat_threshold:
                pose_type = pose_res.get('pose_type', 'suspicious')
                indicators = pose_res.get('indicators', [])
                # Map pose types to event types (use analyzer for legacy mapping when available)
                mapped_label = pose_type
                try:
                    # Use the analyzer instance attached to this detector (self)
                    analyzer = getattr(self, 'gait_analyzer', None)
                    if analyzer is not None and hasattr(analyzer, 'map_label_to_legacy'):
                        mapped_label = analyzer.map_label_to_legacy(pose_type)
                except Exception:
                    mapped_label = pose_type

                event_type_map = {
                    'threatening': 'aggressive_behavior',
                    'highly_suspicious': 'suspicious_behavior',
                    'emergency': 'person_in_distress',
                    'suspicious': 'suspicious_behavior'
                }

                event_type = event_type_map.get(mapped_label, 'suspicious_behavior')

                # Compute optional severity: if analyzer exposes a sprint/baseline ratio in metadata, use it
                severity = pose_res.get('threat_level', 0.0)
                # If the analyzer supported velocity-based severity, override confidence accordingly
                # (Gait analyzer _detect_sudden_sprint may be used elsewhere to append 'sudden_sprint')

                events.append(DetectionEvent(
                    event_type=event_type,
                    confidence=float(severity),
                    track_ids=[tid],
                    description=f"{pose_type.replace('_', ' ').title()}: {', '.join(indicators)}",
                    timestamp=time.time(),
                    metadata={
                        'pose_type': pose_type,
                        'indicators': indicators,
                        'frame_num': self.current_frame,
                        # include severity for downstream consumers
                        'severity': float(severity)
                    }
                ))
                try:
                    print(f"[PoseAnalysisDetector][POSE] emitted {event_type} for tid={tid} score={pose_res.get('threat_level',0):.3f}")
                except Exception:
                    pass
                
                self.last_alert_time[(tid, 'pose')] = time.time()
        
        # 3. GROUP BEHAVIOR ANALYSIS
        if len(valid_tracks) >= 2:
            # Check cooldown for group analysis
            if time.time() - self.last_alert_time[('group', 'all')] < self.alert_cooldown:
                return events
            
            # Prepare tracks dict for group analysis
            tracks_dict = {}
            for tid, obj in valid_tracks.items():
                tracks_dict[tid] = {
                    'keypoints': np.asarray(obj.get('pose_keypoints')),
                    'bbox': obj.get('bbox'),
                    'position': self._get_position_from_bbox(obj.get('bbox'))
                }
            
            # Analyze group coordination
            group_res = self.gait_analyzer.analyze_group_behavior(tracks_dict)
            
            if group_res.get('coordination_score', 0) > self.group_coordination_threshold:
                group_behavior = group_res.get('group_behavior', 'coordinated')
                behaviors = group_res.get('behaviors', [])
                
                # Map group behaviors to event types
                event_type_map = {
                    'tight_formation': 'Coordinated',
                    'tight_coordinated_formation': 'Coordinated',
                    'surrounding_formation': 'Coordinated',  # Maps circle formation to Coordinated
                    'blocking_formation': 'Suspicious',     # Blocking is usually hostile
                    'stalking_pattern': 'Suspicious'
                }
                
                # Use first specific behavior or default
                event_type = 'Coordinated'
                desc = f"Group behavior: {group_behavior.replace('_', ' ')}"
                for behavior in behaviors:
                    if behavior in event_type_map:
                        event_type = event_type_map[behavior]
                        # Custom description for Circle
                        if behavior == 'surrounding_formation':
                            desc = "Coordinated: Forming a circle"
                        break
                
                # Get all track IDs in the group
                group_track_ids = list(valid_tracks.keys())
                
                events.append(DetectionEvent(
                    event_type=event_type,
                    confidence=group_res.get('coordination_score', 0.0),
                    track_ids=group_track_ids,
                    description=desc,
                    timestamp=time.time(),
                    metadata={
                        'group_behavior': group_behavior,
                        'behaviors': behaviors,
                        'group_size': group_res.get('group_size', len(group_track_ids)),
                        'frame_num': self.current_frame
                    }
                ))
                try:
                    print(f"[PoseAnalysisDetector][GROUP] emitted {event_type} for tracks={group_track_ids} score={group_res.get('coordination_score',0):.3f}")
                except Exception:
                    pass
                
                self.last_alert_time[('group', 'all')] = time.time()
        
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
            # Clear alert cooldowns for this track
            for key in list(self.last_alert_time.keys()):
                if isinstance(key, tuple) and key[0] == track_id:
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

    def _get_behavior_metric_info(self, behavior: str, metrics: Dict[str, Any]):
        """
        Return a tuple (metric_key, metric_value) that best explains the given behavior
        using the provided gait metrics. If no matching metric is available, returns
        (None, None).
        """
        # Mapping from behavior -> metric key used in gait metrics
        mapping = {
            'stop_start': 'stop_start_score',
            'erratic_path': 'path_deviation',
            'wide_legged': 'leg_spread',
            'hesitant': 'hesitation_score',
            'sneak_gait': 'crouch_score',
            'asymmetric_stride': 'asymmetry',
            'loop_gait': 'loop_detected'
        }

        key = mapping.get(behavior)
        if key is None:
            return (None, None)

        # Safely extract value
        try:
            val = metrics.get(key)
        except Exception:
            val = None

        return (key, val)