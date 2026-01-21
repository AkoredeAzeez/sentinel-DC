"""
Advanced gait and pose analyzer for security/surveillance applications.
Detects suspicious behavioral patterns through walking style and body posture analysis.

FIXED VERSION - Returns clean 4-category classifications:
- Gait: 'normal', 'suspicious', 'criminal', 'emergency'
- Pose: 'neutral', 'suspicious', 'emergency', 'coordinated'
- Group: 'neutral', 'suspicious', 'coordinated'

COORDINATE-AWARE: Uses the coordinate system configuration to correctly 
interpret "up", "down", "above", "below" regardless of image coordinate convention.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

# Import coordinate system for correct spatial comparisons
from pose_pipeline.coordinate_system import get_default_coordinator, CoordinateConfig


class AdvancedGaitAnalyzer:
    """Comprehensive gait and pose pattern analyzer with clean category system."""
    
    def __init__(self, cfg: Dict[str, Any] = None, external_gait_classifier=None):
        """
        Args:
            cfg: Configuration dictionary for gait analysis.
            external_gait_classifier: Optional external classifier (e.g., OpenGait).
        """
        self.cfg = cfg or {}
        self.external_gait_classifier = external_gait_classifier
        
        # Coordinate system for spatial reasoning
        self._coord: Optional[CoordinateConfig] = None
        
        if self.external_gait_classifier is not None:
            model_name = getattr(self.external_gait_classifier, 'model_name', None)
            if model_name:
                print(f"[AdvancedGaitAnalyzer] Using gait model: {model_name}")
        
        # History tracking (frames)
        history_len = self.cfg.get('history_length', 90)
        self.position_history = defaultdict(lambda: deque(maxlen=history_len))
        self.velocity_history = defaultdict(lambda: deque(maxlen=history_len))
        self.ankle_history = defaultdict(lambda: deque(maxlen=history_len))
        self.arm_swing_history = defaultdict(lambda: deque(maxlen=history_len))
        
        # Detection thresholds - normalized where possible
        self.thresholds = {
            'stop_start_pause_threshold': self.cfg.get('stop_start_pause', 0.3),
            'zigzag_angle_threshold': self.cfg.get('zigzag_angle', 30),
            'loop_distance_threshold': self.cfg.get('loop_distance', 50),
            'stalking_distance_range': self.cfg.get('stalking_range', (30, 100)),
            'group_proximity_threshold': self.cfg.get('group_proximity', 150),
            'speed_change_threshold': self.cfg.get('speed_change', 2.0),
            'min_keypoint_confidence': self.cfg.get('min_keypoint_confidence', 0.50),
            'crouch_reference_fraction': self.cfg.get('crouch_reference_fraction', 0.25),
            'face_confidence_threshold': self.cfg.get('face_confidence_threshold', 0.30),
            'wrist_confidence_threshold': self.cfg.get('wrist_confidence_threshold', 0.30),
        }
        
        # Normalized thresholds (relative to person height)
        self.normalized_thresholds = {
            'forward_lean_ratio': self.cfg.get('forward_lean_ratio', 0.15),
            'arm_extension_ratio': self.cfg.get('arm_extension_ratio', 0.25),
            'arms_raised_ratio': self.cfg.get('arms_raised_ratio', 0.20),
            'phone_proximity_ratio': self.cfg.get('phone_proximity_ratio', 0.35),
        }
        
        # Track person heights for normalization
        self._person_heights = deque(maxlen=100)
    
    # ==================== COORDINATE SYSTEM HELPERS ====================
    
    @property
    def coord(self) -> CoordinateConfig:
        """Get the coordinate system configuration (lazy load)."""
        if self._coord is None:
            self._coord = get_default_coordinator()
        return self._coord
    
    def is_above(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """
        Check if point1 is PHYSICALLY ABOVE point2 using coordinate system.
        Works correctly regardless of whether Y increases up or down.
        """
        return self.coord.is_above(point1, point2)
    
    def is_below(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """Check if point1 is PHYSICALLY BELOW point2."""
        return self.coord.is_below(point1, point2)
    
    def vertical_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """
        Get the signed vertical distance from point1 to point2.
        Positive = point2 is above point1.
        """
        return self.coord.vertical_distance(point1, point2)
    
    def get_spine_angle(self, keypoints: np.ndarray) -> float:
        """
        Calculate the spine angle from vertical (0° = upright, 90° = horizontal).
        Uses coordinate system to correctly determine "vertical".
        """
        try:
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2
            return self.coord.spine_angle(shoulders, hips)
        except Exception:
            return 0.0  # Default to upright if calculation fails
    
    def is_upright(self, keypoints: np.ndarray, threshold_deg: float = 30) -> bool:
        """Check if person is standing upright (spine angle < threshold from vertical)."""
        try:
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2
            return self.coord.is_upright(shoulders, hips, threshold_deg)
        except Exception:
            return True  # Default to upright if calculation fails
    
    def is_horizontal(self, keypoints: np.ndarray, threshold_deg: float = 60) -> bool:
        """Check if person is lying down (spine angle > threshold from vertical)."""
        try:
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2
            return self.coord.is_horizontal(shoulders, hips, threshold_deg)
        except Exception:
            return False  # Default to not horizontal if calculation fails
    
    # ==================== ANALYSIS METHODS ====================
    
    def analyze_all(self, track_id: int, keypoint_sequence: List[Dict[str, Any]], 
                   current_keypoints: np.ndarray = None, frame_num: int = 0, 
                   group_tracks: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Unified analysis: gait, pose, and group behavior.
        
        Returns:
            Dict with 'gait', 'pose', 'group' keys, each containing category and details
        """
        results = {}
        
        # Gait analysis (multi-frame)
        gait_result = self.analyze_gait(track_id, keypoint_sequence)
        results['gait'] = gait_result
        
        # Pose analysis (single-frame)
        if current_keypoints is not None:
            pose_result = self.analyze_pose(current_keypoints, frame_num)
            results['pose'] = pose_result
        
        # Group behavior analysis
        if group_tracks is not None:
            group_result = self.analyze_group_behavior(group_tracks)
            results['group'] = group_result
        
        return results
    
    def analyze_gait(self, track_id: int, keypoint_sequence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Comprehensive gait analysis.
        
        Returns:
            {
                'category': 'normal' | 'suspicious' | 'criminal' | 'emergency',
                'confidence': float,
                'behaviors': List[str],  # Specific behaviors detected
                'metrics': Dict[str, float],
                'description': str  # Human-readable description
            }
        """
        if len(keypoint_sequence) < 10:
            return {
                'category': 'normal',
                'confidence': 0.0,
                'behaviors': [],
                'metrics': {},
                'description': 'Insufficient data'
            }
        
        # Extract metrics
        metrics = self._extract_gait_metrics(keypoint_sequence)
        
        # Detect specific behaviors
        behaviors = []
        behavior_scores = {}
        
        # Category A: Suspicious behaviors
        if metrics['stop_start_score'] > 0.4:
            behaviors.append('stop_start')
            behavior_scores['stop_start'] = metrics['stop_start_score']
        
        if metrics['path_deviation'] > 0.5:
            behaviors.append('erratic_path')
            behavior_scores['erratic_path'] = metrics['path_deviation']
        
        if metrics['hesitation_score'] > 0.5:
            behaviors.append('hesitant')
            behavior_scores['hesitant'] = metrics['hesitation_score']
        
        if metrics.get('camera_avoidance_score', 0.0) > 0.5:
            behaviors.append('camera_avoidance')
            behavior_scores['camera_avoidance'] = metrics['camera_avoidance_score']
        
        if metrics['leg_spread'] > 0.6:
            behaviors.append('wide_legged')
            behavior_scores['wide_legged'] = metrics['leg_spread']
        
        # Category B: Criminal/Evasive behaviors
        sneak_score = self._compute_sneak_score(metrics, keypoint_sequence)
        if sneak_score > 0.45:
            behaviors.append('sneak_gait')
            behavior_scores['sneak_gait'] = sneak_score
        
        if metrics['loop_detected']:
            behaviors.append('loop_gait')
            behavior_scores['loop_gait'] = 0.8
        
        if self._detect_stalking_in_sequence(track_id):
            behaviors.append('stalking_pattern')
            behavior_scores['stalking_pattern'] = 0.85
        
        # Category C: Emergency behaviors
        if metrics.get('combined_stumble_score', 0.0) > 0.5:
            behaviors.append('stumbling')
            behavior_scores['stumbling'] = metrics['combined_stumble_score']
        
        if metrics.get('fall_score', 0.0) > 0.4:
            behaviors.append('falling')
            behavior_scores['falling'] = metrics['fall_score']
        
        if metrics.get('glance_back_score', 0.0) > 0.4:
            behaviors.append('running_glancing_back')
            behavior_scores['running_glancing_back'] = metrics['glance_back_score']
        
        if self._detect_sudden_sprint(track_id):
            behaviors.append('sudden_sprint')
            behavior_scores['sudden_sprint'] = 0.9
        
        if metrics.get('dragging_score', 0.0) > 0.5:
            behaviors.append('dragging_gait')
            behavior_scores['dragging_gait'] = metrics['dragging_score']
        
        # Classify into clean categories
        category, confidence, description = self._classify_gait_category(
            behaviors, behavior_scores, metrics
        )
        
        return {
            'category': category,
            'confidence': confidence,
            'behaviors': behaviors,
            'metrics': metrics,
            'description': description
        }
    
    def analyze_pose(self, keypoints: np.ndarray, frame_num: int = 0) -> Dict[str, Any]:
        """
        Single-frame pose analysis.
        
        Returns:
            {
                'category': 'neutral' | 'suspicious' | 'emergency' | 'coordinated',
                'confidence': float,
                'indicators': List[str],
                'description': str
            }
        """
        if keypoints is None or keypoints.shape[0] != 17:
            return {
                'category': 'neutral',
                'confidence': 0.0,
                'indicators': [],
                'description': 'Unknown pose'
            }
        
        indicators = []
        indicator_scores = {}
        
        # Get person height for normalization
        person_height = self._estimate_person_height(keypoints)
        
        # Emergency indicators (highest priority)
        orientation = self._detect_body_orientation_state(keypoints)
        if orientation == 'lying_motionless':
            indicators.append('lying_motionless')
            indicator_scores['lying_motionless'] = 0.95
        elif orientation == 'crawling':
            indicators.append('crawling')
            indicator_scores['crawling'] = 0.85
        
        distress_score = self._detect_distress(keypoints, person_height)
        if distress_score > 0.6:
            indicators.append('distress')
            indicator_scores['distress'] = distress_score
        
        # Neutral indicators
        if self._detect_phone_use(keypoints, person_height):
            indicators.append('phone_use')
            indicator_scores['phone_use'] = 0.3  # Reduces suspicion
        
        # Suspicious indicators
        if self._detect_face_concealment(keypoints):
            indicators.append('face_concealed')
            indicator_scores['face_concealed'] = 0.7
        
        if self._detect_hands_hidden(keypoints):
            indicators.append('hands_hidden')
            indicator_scores['hands_hidden'] = 0.5
        
        crouch_score = self._detect_crouching(keypoints, person_height)
        if crouch_score > 0.6:
            indicators.append('crouching')
            indicator_scores['crouching'] = crouch_score
        
        aggressive_score = self._detect_aggressive_stance(keypoints, person_height)
        if aggressive_score > 0.6:
            indicators.append('aggressive_stance')
            indicator_scores['aggressive_stance'] = aggressive_score
        
        if self._detect_arms_raised(keypoints, person_height):
            indicators.append('arms_raised')
            indicator_scores['arms_raised'] = 0.9
        
        # Classify into clean categories
        category, confidence, description = self._classify_pose_category(
            indicators, indicator_scores
        )
        
        return {
            'category': category,
            'confidence': confidence,
            'indicators': indicators,
            'description': description
        }
    
    def analyze_group_behavior(self, tracks_dict: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Multi-person interaction analysis.
        
        Returns:
            {
                'category': 'neutral' | 'suspicious' | 'coordinated',
                'confidence': float,
                'behaviors': List[str],
                'description': str,
                'group_size': int
            }
        """
        if len(tracks_dict) < 2:
            return {
                'category': 'neutral',
                'confidence': 0.0,
                'behaviors': [],
                'description': 'Single person',
                'group_size': len(tracks_dict)
            }
        
        positions = []
        track_ids = []
        for tid, data in tracks_dict.items():
            bbox = data.get('bbox')
            if bbox:
                x, y, w, h = bbox
                positions.append([x + w/2, y + h/2])
                track_ids.append(tid)
        
        if len(positions) < 2:
            return {
                'category': 'neutral',
                'confidence': 0.0,
                'behaviors': [],
                'description': 'Insufficient position data',
                'group_size': len(tracks_dict)
            }
        
        positions = np.array(positions)
        behaviors = []
        behavior_scores = {}
        
        # Analyze group formations
        distances = self._compute_pairwise_distances(positions)
        avg_distance = np.mean(distances)
        
        # Tight formation
        if avg_distance < self.thresholds['group_proximity_threshold']:
            alignment_score = self._compute_movement_alignment(track_ids)
            if alignment_score > 0.6:
                behaviors.append('tight_coordinated_formation')
                behavior_scores['tight_coordinated_formation'] = alignment_score
            else:
                behaviors.append('tight_formation')
                behavior_scores['tight_formation'] = 0.6
        
        # Circle formation
        circularity = self._detect_circle_formation(positions)
        if circularity > 0.6:
            behaviors.append('surrounding_formation')
            behavior_scores['surrounding_formation'] = circularity
        
        # Linear formation (blocking)
        linearity = self._detect_linear_formation(positions)
        if linearity > 0.7:
            behaviors.append('blocking_formation')
            behavior_scores['blocking_formation'] = linearity
        
        # Stalking pattern
        if self._detect_stalking_pattern(tracks_dict):
            behaviors.append('stalking_pattern')
            behavior_scores['stalking_pattern'] = 0.85
        
        # Decoy pattern
        if self._detect_decoy_pattern(tracks_dict):
            behaviors.append('decoy_pattern')
            behavior_scores['decoy_pattern'] = 0.80
        
        # Classify into categories
        category, confidence, description = self._classify_group_category(
            behaviors, behavior_scores, len(positions)
        )
        
        return {
            'category': category,
            'confidence': confidence,
            'behaviors': behaviors,
            'description': description,
            'group_size': len(positions)
        }
    
    # ==================== CLASSIFICATION METHODS ====================
    
    def _classify_gait_category(self, behaviors: List[str], scores: Dict[str, float], 
                                metrics: Dict[str, float]) -> Tuple[str, float, str]:
        """
        Classify gait into: normal, suspicious, criminal, emergency.
        
        Returns: (category, confidence, description)
        """
        if not behaviors:
            # Check if genuinely normal or just no data
            normality = metrics.get('normality_score', 0.0)
            if normality > 0.7:
                return ('normal', normality, 'Normal walking pattern')
            return ('normal', 0.5, 'No anomalies detected')
        
        # Emergency takes highest priority
        emergency_behaviors = {'stumbling', 'running_glancing_back', 'sudden_sprint', 'dragging_gait', 'falling'}
        emergency_detected = [b for b in behaviors if b in emergency_behaviors]
        if emergency_detected:
            max_score = max(scores.get(b, 0) for b in emergency_detected)
            return ('emergency', max_score, f"Emergency: {', '.join(emergency_detected)}")
        
        # Criminal/Evasive behaviors
        criminal_behaviors = {'sneak_gait', 'stalking_pattern', 'loop_gait'}
        criminal_detected = [b for b in behaviors if b in criminal_behaviors]
        if criminal_detected:
            max_score = max(scores.get(b, 0) for b in criminal_detected)
            return ('criminal', max_score, f"Criminal/Evasive: {', '.join(criminal_detected)}")
        
        # Suspicious behaviors
        suspicious_behaviors = {'stop_start', 'erratic_path', 'hesitant', 'camera_avoidance', 'wide_legged'}
        suspicious_detected = [b for b in behaviors if b in suspicious_behaviors]
        if suspicious_detected:
            max_score = max(scores.get(b, 0) for b in suspicious_detected)
            return ('suspicious', max_score, f"Suspicious: {', '.join(suspicious_detected)}")
        
        # Default
        return ('suspicious', 0.5, f"Anomalous: {', '.join(behaviors)}")
    
    def _classify_pose_category(self, indicators: List[str], scores: Dict[str, float]) -> Tuple[str, float, str]:
        """
        Classify pose into: neutral, suspicious, emergency, coordinated.
        
        Returns: (category, confidence, description)
        """
        if not indicators:
            return ('neutral', 0.5, 'Neutral standing/sitting')
        
        # Emergency (highest priority)
        emergency_indicators = {'lying_motionless', 'crawling', 'distress'}
        emergency_detected = [i for i in indicators if i in emergency_indicators]
        if emergency_detected:
            max_score = max(scores.get(i, 0) for i in emergency_detected)
            desc = emergency_detected[0].replace('_', ' ').title()
            return ('emergency', max_score, f"Emergency: {desc}")
        
        # Phone use neutralizes minor suspicious indicators
        if 'phone_use' in indicators:
            other_indicators = [i for i in indicators if i != 'phone_use']
            if not other_indicators:
                return ('neutral', 0.8, 'Neutral: Phone use')
            # If only minor suspicious indicators with phone, still neutral
            minor_suspicious = {'hands_hidden', 'crouching'}
            if all(i in minor_suspicious for i in other_indicators):
                return ('neutral', 0.6, 'Neutral: Phone use (minor indicators present)')
        
        # Suspicious
        suspicious_indicators = {'face_concealed', 'hands_hidden', 'crouching', 
                                'aggressive_stance', 'arms_raised'}
        suspicious_detected = [i for i in indicators if i in suspicious_indicators]
        if suspicious_detected:
            max_score = max(scores.get(i, 0) for i in suspicious_detected)
            
            # Differentiate threatening vs concealment
            threatening = {'aggressive_stance', 'arms_raised'}
            if any(i in threatening for i in suspicious_detected):
                return ('suspicious', max_score, 'Suspicious: Threatening stance')
            else:
                return ('suspicious', max_score, f"Suspicious: {', '.join(suspicious_detected)}")
        
        # Default neutral
        return ('neutral', 0.5, 'Neutral pose')
    
    def _classify_group_category(self, behaviors: List[str], scores: Dict[str, float], 
                                 group_size: int) -> Tuple[str, float, str]:
        """
        Classify group into: neutral, suspicious, coordinated.
        
        Returns: (category, confidence, description)
        """
        if not behaviors:
            return ('neutral', 0.5, f'Dispersed group ({group_size} people)')
        
        # Suspicious patterns
        suspicious_behaviors = {'stalking_pattern', 'decoy_pattern', 'blocking_formation'}
        suspicious_detected = [b for b in behaviors if b in suspicious_behaviors]
        if suspicious_detected:
            max_score = max(scores.get(b, 0) for b in suspicious_detected)
            return ('suspicious', max_score, f"Suspicious: {', '.join(suspicious_detected)}")
        
        # Coordinated patterns
        coordinated_behaviors = {'tight_coordinated_formation', 'surrounding_formation', 'tight_formation'}
        coordinated_detected = [b for b in behaviors if b in coordinated_behaviors]
        if coordinated_detected:
            max_score = max(scores.get(b, 0) for b in coordinated_detected)
            
            # Special case for circle
            if 'surrounding_formation' in coordinated_detected:
                return ('coordinated', max_score, 'Coordinated: Forming a circle')
            
            return ('coordinated', max_score, f"Coordinated: {coordinated_detected[0].replace('_', ' ')}")
        
        return ('neutral', 0.5, f'Group of {group_size}')
    
    # ==================== METRIC EXTRACTION ====================
    
    def _extract_gait_metrics(self, seq: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract gait metrics from keypoint sequence."""
        metrics = {}
        
        centers = []
        velocities = []
        ankle_positions_l = []
        ankle_positions_r = []
        shoulder_hip_dists = []
        
        for i, entry in enumerate(seq):
            k = entry.get('keypoints')
            if k is None:
                continue
            
            try:
                # Center of mass
                hip_center = (k[11][:2] + k[12][:2]) / 2
                centers.append(hip_center)
                
                if i > 0 and len(centers) > 1:
                    vel = np.linalg.norm(centers[-1] - centers[-2])
                    velocities.append(vel)
                
                ankle_positions_l.append(k[15][:2])
                ankle_positions_r.append(k[16][:2])
                
                shoulders = (k[5][:2] + k[6][:2]) / 2
                sh_dist = np.linalg.norm(hip_center - shoulders)
                shoulder_hip_dists.append(sh_dist)
            except Exception:
                continue
        
        # Stop-start detection
        if len(velocities) > 5:
            vel_std = np.std(velocities)
            vel_mean = np.mean(velocities)
            metrics['stop_start_score'] = min(1.0, vel_std / max(0.1, vel_mean))
        else:
            metrics['stop_start_score'] = 0.0
        
        # Path deviation (zigzag)
        if len(centers) > 10:
            angles = []
            for i in range(2, len(centers)):
                v1 = centers[i-1] - centers[i-2]
                v2 = centers[i] - centers[i-1]
                if np.linalg.norm(v1) > 1 and np.linalg.norm(v2) > 1:
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
                    angles.append(angle)
            metrics['path_deviation'] = np.mean(angles) / 90.0 if angles else 0.0
        else:
            metrics['path_deviation'] = 0.0
        
        # Leg spread
        if len(ankle_positions_l) > 5:
            spreads = [np.linalg.norm(l - r) for l, r in zip(ankle_positions_l, ankle_positions_r)]
            avg_spread = np.mean(spreads)
            metrics['leg_spread'] = min(1.0, avg_spread / 100.0)
        else:
            metrics['leg_spread'] = 0.0
        
        # Hesitation
        if len(centers) > 15:
            forward_backward = sum(
                1 for i in range(2, len(centers))
                if np.dot(centers[i-1] - centers[i-2], centers[i] - centers[i-1]) < 0
            )
            metrics['hesitation_score'] = forward_backward / max(1, len(centers) - 2)
        else:
            metrics['hesitation_score'] = 0.0
        
        # Crouch score (normalized)
        if shoulder_hip_dists:
            avg_sh_dist = np.mean(shoulder_hip_dists)
            person_height = max(shoulder_hip_dists) * 4  # Rough estimate
            if person_height > 0:
                ref_frac = self.thresholds['crouch_reference_fraction']
                normalized = avg_sh_dist / max(1.0, person_height * ref_frac)
                metrics['crouch_score'] = max(0.0, 1.0 - normalized)
            else:
                metrics['crouch_score'] = 0.0
        else:
            metrics['crouch_score'] = 0.0
        
        # Asymmetry
        if len(ankle_positions_l) > 5 and len(ankle_positions_r) > 5:
            l_range = np.ptp([p[0] for p in ankle_positions_l])
            r_range = np.ptp([p[0] for p in ankle_positions_r])
            metrics['asymmetry'] = abs(l_range - r_range) / max(1.0, max(l_range, r_range))
        else:
            metrics['asymmetry'] = 0.0
        
        # Stumble score (original horizontal jerk)
        if len(velocities) > 5:
            jerk = np.mean(np.abs(np.diff(velocities)))
            mean_v = max(1e-3, np.mean(velocities))
            metrics['stumble_score'] = min(1.0, jerk / mean_v)
        else:
            metrics['stumble_score'] = 0.0
        
        # Enhanced fall/stumble detection (vertical motion)
        fall_metrics = self._detect_fall_stumble(seq)
        metrics.update(fall_metrics)
        
        # Combine horizontal and vertical stumble detection
        horizontal_stumble = metrics['stumble_score']
        vertical_fall = fall_metrics['fall_score']
        vertical_stumble = fall_metrics['stumble_score']
        
        # Prioritize vertical detection for falls/stumbles
        metrics['combined_stumble_score'] = max(horizontal_stumble, vertical_fall, vertical_stumble)
        
        # Loop detection
        metrics['loop_detected'] = self._detect_loop_pattern(centers)
        
        # Camera avoidance
        metrics['camera_avoidance_score'] = self._compute_camera_avoidance(seq, centers)
        
        # Glance back score
        metrics['glance_back_score'] = self._compute_glance_back_score(seq, velocities)
        
        # Dragging gait
        metrics['dragging_score'] = self._compute_dragging_score(ankle_positions_l, ankle_positions_r)
        
        # Normality score
        metrics['normality_score'] = self._compute_normality_score(metrics, seq)
        
        return metrics
    
    # ==================== HELPER METHODS ====================
    
    def _estimate_person_height(self, keypoints: np.ndarray) -> float:
        """Estimate person height from keypoints for normalization."""
        try:
            min_conf = self.thresholds['min_keypoint_confidence']
            ys = [kp[1] for kp in keypoints[:, :2] if len(keypoints[0]) > 2 and keypoints[np.where(keypoints[:, 1] == kp[1])[0][0], 2] > min_conf]
            if ys:
                height = max(ys) - min(ys)
                self._person_heights.append(height)
                return max(1.0, height)
        except Exception:
            pass
        
        # Use stored average if available
        if self._person_heights:
            return np.mean(self._person_heights)
        return 80.0  # Default fallback
    
    def _detect_loop_pattern(self, centers: List[np.ndarray]) -> bool:
        """Detect if person returns to same location."""
        if len(centers) < 30:
            return False
        
        current = centers[-1]
        for i in range(len(centers) - 20):
            if np.linalg.norm(current - centers[i]) < self.thresholds['loop_distance_threshold']:
                return True
        return False
    
    def _compute_camera_avoidance(self, seq: List[Dict[str, Any]], centers: List[np.ndarray]) -> float:
        """Compute camera avoidance score from head orientation vs motion."""
        try:
            head_angles = []
            for i, entry in enumerate(seq):
                k = entry.get('keypoints')
                if k is None or i >= len(centers) or i == 0:
                    continue
                
                try:
                    nose = np.array(k[0][:2])
                    shoulders = (np.array(k[5][:2]) + np.array(k[6][:2])) / 2.0
                    head_vec = nose - shoulders
                    motion_vec = centers[i] - centers[i-1]
                    
                    if np.linalg.norm(motion_vec) > 1e-3 and np.linalg.norm(head_vec) > 1e-3:
                        cos_angle = np.dot(head_vec, motion_vec) / (
                            np.linalg.norm(head_vec) * np.linalg.norm(motion_vec)
                        )
                        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0)) * 180.0 / np.pi
                        head_angles.append(angle)
                except Exception:
                    continue
            
            if head_angles:
                bad = sum(1 for a in head_angles if a > 50)
                return bad / float(len(head_angles))
            return 0.0
        except Exception:
            return 0.0
    
    def _compute_glance_back_score(self, seq: List[Dict[str, Any]], velocities: List[float]) -> float:
        """Detect running while glancing back."""
        try:
            glance_count = 0
            total_count = 0
            
            for i, entry in enumerate(seq[1:], 1):
                k = entry.get('keypoints')
                if k is None or i >= len(seq):
                    continue
                
                try:
                    nose = np.array(k[0][:2])
                    shoulders = (np.array(k[5][:2]) + np.array(k[6][:2])) / 2.0
                    prev_k = seq[i-1].get('keypoints')
                    if prev_k is None:
                        continue
                    
                    prev_center = (np.array(prev_k[11][:2]) + np.array(prev_k[12][:2])) / 2.0
                    curr_center = (np.array(k[11][:2]) + np.array(k[12][:2])) / 2.0
                    
                    head_vec = nose - shoulders
                    motion_vec = curr_center - prev_center
                    
                    if np.linalg.norm(motion_vec) > 1e-3 and np.linalg.norm(head_vec) > 1e-3:
                        cos_angle = np.dot(head_vec, motion_vec) / (
                            np.linalg.norm(head_vec) * np.linalg.norm(motion_vec)
                        )
                        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0)) * 180.0 / np.pi
                        
                        if angle > 120:  # Looking opposite to motion
                            glance_count += 1
                        total_count += 1
                except Exception:
                    continue
            
            if total_count > 0 and velocities:
                glance_frac = glance_count / total_count
                recent_speed = np.mean(velocities[-3:]) if len(velocities) >= 3 else np.mean(velocities)
                if recent_speed > 8.0:  # Fast movement
                    return min(1.0, glance_frac * 1.5)
                return glance_frac * 0.5
            return 0.0
        except Exception:
            return 0.0
    
    def _compute_dragging_score(self, ankle_l: List[np.ndarray], ankle_r: List[np.ndarray]) -> float:
        """Detect reduced stride (dragging/carrying)."""
        try:
            if len(ankle_l) < 5 or len(ankle_r) < 5:
                return 0.0
            
            l_moves = [np.linalg.norm(ankle_l[i] - ankle_l[i-1]) for i in range(1, len(ankle_l))]
            r_moves = [np.linalg.norm(ankle_r[i] - ankle_r[i-1]) for i in range(1, len(ankle_r))]
            avg_stride = (np.mean(l_moves) + np.mean(r_moves)) / 2.0
            
            # Expected stride (rough estimate)
            expected_stride = 15.0  # pixels per frame
            stride_factor = 1.0 - min(1.0, avg_stride / expected_stride)
            
            return max(0.0, stride_factor)
        except Exception:
            return 0.0
    
    def _compute_normality_score(self, metrics: Dict[str, float], seq: List[Dict[str, Any]]) -> float:
        """Compute how normal the gait appears."""
        try:
            # Low scores on anomaly metrics = more normal
            anomaly_sum = (
                metrics.get('stop_start_score', 0.0) * 0.3 +
                metrics.get('path_deviation', 0.0) * 0.25 +
                metrics.get('hesitation_score', 0.0) * 0.2 +
                metrics.get('crouch_score', 0.0) * 0.15 +
                metrics.get('asymmetry', 0.0) * 0.1
            )
            return max(0.0, 1.0 - anomaly_sum)
        except Exception:
            return 0.5
    
    def _compute_sneak_score(self, metrics: Dict[str, float], seq: List[Dict[str, Any]]) -> float:
        """Compute sneak gait score."""
        try:
            crouch = metrics.get('crouch_score', 0.0)
            hesitation = metrics.get('hesitation_score', 0.0)
            
            # Slow, careful movement
            centers = []
            for entry in seq:
                k = entry.get('keypoints')
                if k is not None:
                    try:
                        centers.append((k[11][:2] + k[12][:2]) / 2)
                    except Exception:
                        continue
            
            if len(centers) > 1:
                speeds = [np.linalg.norm(centers[i] - centers[i-1]) for i in range(1, len(centers))]
                avg_speed = np.mean(speeds) if speeds else 0
                slow_factor = 1.0 - min(1.0, avg_speed / 10.0)
            else:
                slow_factor = 0.0
            
            return min(1.0, 0.5 * crouch + 0.3 * slow_factor + 0.2 * hesitation)
        except Exception:
            return 0.0
    
    def _detect_face_concealment(self, k: np.ndarray) -> bool:
        """Detect hidden face."""
        try:
            face_conf = k[0:5, 2]
            return np.mean(face_conf) < self.thresholds['face_confidence_threshold']
        except Exception:
            return False
    
    def _detect_hands_hidden(self, k: np.ndarray) -> bool:
        """Detect hidden hands."""
        try:
            return np.mean([k[9, 2], k[10, 2]]) < self.thresholds['wrist_confidence_threshold']
        except Exception:
            return False
    
    def _detect_aggressive_stance(self, k: np.ndarray, person_height: float) -> float:
        """Detect aggressive stance with normalized thresholds."""
        score = 0.0
        try:
            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            
            # Forward lean (normalized)
            lean = shoulders[1] - hips[1]
            if lean < -person_height * self.normalized_thresholds['forward_lean_ratio']:
                score += 0.4
            
            # Arms extended
            left_arm_ext = k[9][0] - k[5][0]
            right_arm_ext = k[10][0] - k[6][0]
            threshold = person_height * self.normalized_thresholds['arm_extension_ratio']
            if left_arm_ext > threshold or right_arm_ext > threshold:
                score += 0.6
        except Exception:
            pass
        
        return min(1.0, score)
    
    def _detect_crouching(self, k: np.ndarray, person_height: float) -> float:
        """Detect crouching with normalized height."""
        try:
            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            # Use vertical_distance for coordinate-aware measurement
            shoulder_hip = abs(self.vertical_distance(tuple(shoulders), tuple(hips)))
            
            expected = person_height * self.thresholds['crouch_reference_fraction']
            normalized = shoulder_hip / max(1.0, expected)
            return max(0.0, 1.0 - normalized)
        except Exception:
            return 0.0
    
    def _detect_arms_raised(self, k: np.ndarray, person_height: float) -> bool:
        """Detect raised arms using coordinate-aware comparison."""
        try:
            shoulders = ((k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2)
            left_wrist = (k[9][0], k[9][1])
            right_wrist = (k[10][0], k[10][1])
            threshold = person_height * self.normalized_thresholds['arms_raised_ratio']
            
            # Check if either wrist is ABOVE shoulders by threshold amount
            left_raised = self.vertical_distance(shoulders, left_wrist) > threshold
            right_raised = self.vertical_distance(shoulders, right_wrist) > threshold
            
            return left_raised or right_raised
        except Exception:
            return False
    
    def _detect_distress(self, k: np.ndarray, person_height: float) -> float:
        """Detect distress posture."""
        score = 0.0
        try:
            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            
            # Slumped posture
            if abs(shoulders[1] - hips[1]) < person_height * 0.15:
                score += 0.5
            
            # Hands near torso
            torso_center = (shoulders + hips) / 2
            l_dist = np.linalg.norm(k[9][:2] - torso_center)
            r_dist = np.linalg.norm(k[10][:2] - torso_center)
            if l_dist < person_height * 0.3 or r_dist < person_height * 0.3:
                score += 0.3
        except Exception:
            pass
        
        return min(1.0, score)
    
    def _detect_phone_use(self, k: np.ndarray, person_height: float) -> bool:
        """Detect phone use."""
        try:
            threshold = person_height * self.normalized_thresholds['phone_proximity_ratio']
            
            # Check left side
            if k[9, 2] > 0.4 and k[3, 2] > 0.4:
                if np.linalg.norm(k[9, :2] - k[3, :2]) < threshold:
                    return True
            
            # Check right side
            if k[10, 2] > 0.4 and k[4, 2] > 0.4:
                if np.linalg.norm(k[10, :2] - k[4, :2]) < threshold:
                    return True
            
            return False
        except Exception:
            return False
    
    def _detect_body_orientation_state(self, k: np.ndarray) -> Optional[str]:
        """
        Detect body orientation using coordinate-aware spine angle.
        
        Returns:
            'lying_motionless' - Person is lying down flat
            'crawling' - Person is on hands and knees
            None - Person is upright or indeterminate
        """
        try:
            # Use coordinate-aware spine angle calculation
            spine_angle = self.get_spine_angle(k)
            
            # If spine is near-horizontal (>60° from vertical)
            if spine_angle > 60:
                shoulders = (k[5][:2] + k[6][:2]) / 2
                hips = (k[11][:2] + k[12][:2]) / 2
                wrists = (k[9][:2] + k[10][:2]) / 2
                knees = (k[13][:2] + k[14][:2]) / 2
                torso = ((shoulders[0] + hips[0]) / 2, (shoulders[1] + hips[1]) / 2)
                
                # Use coordinate system to check if hands/knees are BELOW torso
                # (physically below = on the ground for crawling)
                hands_on_ground = self.is_below(tuple(wrists), torso)
                knees_on_ground = self.is_below(tuple(knees), torso)
                
                # Check if elbows are bent (supporting weight)
                left_elbow = k[7][:2]
                right_elbow = k[8][:2]
                elbows = ((left_elbow[0] + right_elbow[0]) / 2, (left_elbow[1] + right_elbow[1]) / 2)
                
                # Elbows should be between wrists and shoulders for crawling
                elbows_bent = (self.is_below(tuple(elbows), tuple(shoulders)) and 
                              self.is_above(tuple(elbows), tuple(wrists)))
                
                if hands_on_ground and knees_on_ground and elbows_bent:
                    return 'crawling'  # Four-point support
                else:
                    return 'lying_motionless'  # Flat on ground
                    
        except Exception:
            pass
        
        return None
    
    def _detect_fall_stumble(self, seq: List[Dict[str, Any]]) -> Dict[str, float]:
        """Detect falls and stumbles from vertical body motion."""
        try:
            if len(seq) < 10:
                return {'fall_score': 0.0, 'stumble_score': 0.0, 'recovery_detected': False}
            
            # Extract vertical positions
            nose_y = []
            hip_y = []
            ankle_y = []
            knee_y = []
            
            for entry in seq:
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    nose_y.append(k[0][1])  # Nose Y
                    hip_y.append((k[11][1] + k[12][1]) / 2)  # Hip center Y
                    ankle_y.append((k[15][1] + k[16][1]) / 2)  # Ankle center Y
                    knee_y.append((k[13][1] + k[14][1]) / 2)  # Knee center Y
                except Exception:
                    continue
            
            if len(nose_y) < 10:
                return {'fall_score': 0.0, 'stumble_score': 0.0, 'recovery_detected': False}
            
            # Convert to numpy
            nose_y = np.array(nose_y)
            hip_y = np.array(hip_y)
            ankle_y = np.array(ankle_y)
            knee_y = np.array(knee_y)
            
            # Get up direction from coordinate system
            # In standard image coords: up = (0, -1), so moving "up" means Y decreasing
            # In math coords: up = (0, 1), so moving "up" means Y increasing
            up_sign = self.coord._up[1]  # -1 for image coords, +1 for math coords
            
            # 1. Sudden vertical drop (nose moving DOWN rapidly)
            # In image coords: nose Y increasing = dropping down
            # In math coords: nose Y decreasing = dropping down
            nose_vel_y = np.diff(nose_y)
            if up_sign < 0:
                # Image coords: positive velocity = moving down
                sudden_drop = np.any(nose_vel_y > 80)
            else:
                # Math coords: negative velocity = moving down
                sudden_drop = np.any(nose_vel_y < -80)
            
            # 2. Body compression (vertical distance shrinking)
            # This is distance between hip and ankle - should work either way
            body_heights = np.abs(ankle_y - hip_y)
            if len(body_heights) > 5:
                early_avg = np.mean(body_heights[:5])
                late_avg = np.mean(body_heights[-5:])
                compression = early_avg - late_avg
                significant_compression = compression > 80
            else:
                significant_compression = False
            
            # 3. Recovery pattern (down then up)
            if len(nose_y) > 10:
                early_avg = np.mean(nose_y[:5])
                late_avg = np.mean(nose_y[-5:])
                
                if up_sign < 0:
                    # Image coords: recovery = nose Y was high (fallen), now low (standing)
                    middle_peak = np.max(nose_y[5:15]) if len(nose_y) > 15 else np.max(nose_y[5:])
                    fall_recovery = (middle_peak > early_avg + 80 and late_avg < middle_peak - 50)
                else:
                    # Math coords: recovery = nose Y was low (fallen), now high (standing)
                    middle_trough = np.min(nose_y[5:15]) if len(nose_y) > 15 else np.min(nose_y[5:])
                    fall_recovery = (middle_trough < early_avg - 80 and late_avg > middle_trough + 50)
            else:
                fall_recovery = False
            
            # 4. Velocity spike (sudden acceleration in any direction)
            velocities_y = np.abs(nose_vel_y)
            avg_vel = np.mean(velocities_y) if len(velocities_y) > 0 else 0
            velocity_spike = np.max(velocities_y) > avg_vel * 5 if avg_vel > 0 else False
            
            # 5. Knee flexion - knees moving ABOVE hips (coordinate-aware)
            knee_flexion = False
            if len(knee_y) > 5 and len(hip_y) > 5:
                for i in range(len(knee_y)):
                    knee_pt = (0, knee_y[i])
                    hip_pt = (0, hip_y[i])
                    if self.is_above(knee_pt, hip_pt):  # Use coordinate-aware check
                        knee_flexion = True
                        break
            
            # 6. Arm extension (balance recovery)
            arm_extension = False
            for entry in seq[-5:]:
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    person_height = abs(k[0][1] - ankle_y[-1]) if len(ankle_y) > 0 else 100
                    left_arm_ext = abs(k[9][0] - k[5][0])
                    right_arm_ext = abs(k[10][0] - k[6][0])
                    if left_arm_ext > person_height * 0.3 or right_arm_ext > person_height * 0.3:
                        arm_extension = True
                        break
                except Exception:
                    continue
            
            # Combine scores
            fall_indicators = sum([sudden_drop, significant_compression, velocity_spike])
            stumble_indicators = sum([fall_recovery, knee_flexion, arm_extension])
            
            fall_score = min(1.0, fall_indicators / 2.0)
            stumble_score = min(1.0, stumble_indicators / 2.0)
            
            return {
                'fall_score': fall_score,
                'stumble_score': stumble_score,
                'recovery_detected': fall_recovery,
                'sudden_drop': sudden_drop,
                'compression': significant_compression,
                'velocity_spike': velocity_spike,
                'knee_flexion': knee_flexion,
                'arm_extension': arm_extension
            }
            
        except Exception as e:
            print(f"Fall detection error: {e}")
            return {'fall_score': 0.0, 'stumble_score': 0.0, 'recovery_detected': False}
    
    # ==================== HISTORY TRACKING ====================
    
    def update_track_history(self, track_id: int, keypoints: Optional[np.ndarray], 
                            bbox: Optional[Tuple] = None, frame_num: Optional[int] = None):
        """Update per-track history for temporal analysis."""
        pos = None
        
        if keypoints is not None and keypoints.shape[0] == 17:
            try:
                if keypoints[11, 2] > 0.3 and keypoints[12, 2] > 0.3:
                    pos = (keypoints[11, :2] + keypoints[12, :2]) / 2.0
            except Exception:
                pass
        
        if pos is None and bbox is not None:
            x, y, w, h = bbox
            pos = np.array([x + w / 2.0, y + h / 2.0])
        
        if pos is not None:
            self.position_history[track_id].append({'pos': pos, 'frame': frame_num})
            
            hist = self.position_history[track_id]
            if len(hist) >= 2:
                dt = max(1e-3, hist[-1]['frame'] - hist[-2]['frame']) if frame_num else 1.0
                v = np.linalg.norm(hist[-1]['pos'] - hist[-2]['pos']) / dt
                self.velocity_history[track_id].append({'v': v, 'frame': frame_num})
        
        if keypoints is not None and keypoints.shape[0] == 17:
            try:
                self.ankle_history[track_id].append({
                    'left': keypoints[15, :2],
                    'right': keypoints[16, :2],
                    'frame': frame_num
                })
            except Exception:
                pass
    
    def _detect_sudden_sprint(self, track_id: int) -> bool:
        """Detect sudden speed increase."""
        vh = self.velocity_history.get(track_id)
        if not vh or len(vh) < 3:
            return False
        
        try:
            vals = [e['v'] for e in list(vh)[-5:]]
            if len(vals) < 3:
                return False
            
            baseline = np.median(vals[:-1])
            current = vals[-1]
            
            if current > max(8.0, baseline * self.thresholds['speed_change_threshold']):
                return True
        except Exception:
            pass
        
        return False
    
    def _detect_stalking_in_sequence(self, track_id: int) -> bool:
        """Detect if this track is stalking another (from history)."""
        # Simplified version - checks if maintaining consistent distance to another track
        hist = self.position_history.get(track_id)
        if not hist or len(hist) < 10:
            return False
        
        # Check against other tracks
        for other_id, other_hist in self.position_history.items():
            if other_id == track_id or len(other_hist) < 10:
                continue
            
            try:
                # Get recent positions
                my_pos = [e['pos'] for e in list(hist)[-10:]]
                their_pos = [e['pos'] for e in list(other_hist)[-10:]]
                
                if len(my_pos) != len(their_pos):
                    continue
                
                distances = [np.linalg.norm(m - t) for m, t in zip(my_pos, their_pos)]
                mean_dist = np.mean(distances)
                std_dist = np.std(distances)
                
                min_dist, max_dist = self.thresholds['stalking_distance_range']
                if min_dist < mean_dist < max_dist and std_dist < 0.2 * mean_dist:
                    return True
            except Exception:
                continue
        
        return False
    
    # ==================== GROUP ANALYSIS HELPERS ====================
    
    def _compute_pairwise_distances(self, positions: np.ndarray) -> np.ndarray:
        """Compute pairwise distances."""
        n = len(positions)
        distances = []
        for i in range(n):
            for j in range(i+1, n):
                distances.append(np.linalg.norm(positions[i] - positions[j]))
        return np.array(distances) if distances else np.array([])
    
    def _compute_movement_alignment(self, track_ids: List[int]) -> float:
        """Compute how aligned group movement is."""
        try:
            dirs = []
            for tid in track_ids:
                hist = list(self.position_history.get(tid, []))
                if len(hist) >= 5:
                    vec = hist[-1]['pos'] - hist[-5]['pos']
                    norm = np.linalg.norm(vec)
                    if norm > 1e-3:
                        dirs.append(vec / norm)
            
            if len(dirs) >= 2:
                dots = [np.dot(dirs[i], dirs[j]) 
                       for i in range(len(dirs)) 
                       for j in range(i+1, len(dirs))]
                alignment = np.mean(dots)
                return max(0.0, min(1.0, (alignment + 1.0) / 2.0))
        except Exception:
            pass
        
        return 0.0
    
    def _detect_linear_formation(self, positions: np.ndarray) -> float:
        """Detect linear formation (blocking)."""
        if len(positions) < 3:
            return 0.0
        
        try:
            from numpy.linalg import svd
            centered = positions - np.mean(positions, axis=0)
            _, _, vh = svd(centered)
            primary_axis = vh[0]
            
            projections = centered @ primary_axis[:, np.newaxis]
            reconstructed = projections @ primary_axis[np.newaxis, :]
            deviations = np.linalg.norm(centered - reconstructed, axis=1)
            
            avg_deviation = np.mean(deviations)
            return max(0.0, 1.0 - avg_deviation / 50.0)
        except Exception:
            return 0.0
    
    def _detect_circle_formation(self, positions: np.ndarray) -> float:
        """Detect circle formation (surrounding)."""
        if len(positions) < 4:
            return 0.0
        
        try:
            center = np.mean(positions, axis=0)
            distances = [np.linalg.norm(p - center) for p in positions]
            std_dev = np.std(distances)
            mean_dist = np.mean(distances)
            
            circularity = 1.0 - min(1.0, std_dev / max(1, mean_dist))
            return circularity
        except Exception:
            return 0.0
    
    def _detect_stalking_pattern(self, tracks_dict: Dict[int, Dict]) -> bool:
        """Detect stalking in group."""
        track_ids = list(tracks_dict.keys())
        if len(track_ids) < 2:
            return False
        
        for tid in track_ids:
            if self._detect_stalking_in_sequence(tid):
                return True
        
        return False
    
    def _detect_decoy_pattern(self, tracks_dict: Dict[int, Dict]) -> bool:
        """Detect decoy pattern (one loiters, another approaches)."""
        if len(tracks_dict) < 2:
            return False
        
        try:
            for tid_loiter, data_loiter in tracks_dict.items():
                hist_loiter = list(self.position_history.get(tid_loiter, []))
                if len(hist_loiter) < 10:
                    continue
                
                # Check if loitering
                pos_seq = [e['pos'] for e in hist_loiter[-10:]]
                disp = np.linalg.norm(pos_seq[-1] - pos_seq[0])
                if disp > 30:
                    continue
                
                # Check if another track is approaching
                for tid_other, data_other in tracks_dict.items():
                    if tid_other == tid_loiter:
                        continue
                    
                    hist_other = list(self.position_history.get(tid_other, []))
                    vel_hist = list(self.velocity_history.get(tid_other, []))
                    
                    if len(hist_other) < 10 or len(vel_hist) < 5:
                        continue
                    
                    # Check speed increase
                    recent_speed = vel_hist[-1]['v']
                    if recent_speed < 5.0:
                        continue
                    
                    # Check distance decrease
                    earlier_dist = np.linalg.norm(
                        hist_other[-10]['pos'] - hist_loiter[-10]['pos']
                    )
                    later_dist = np.linalg.norm(
                        hist_other[-1]['pos'] - hist_loiter[-1]['pos']
                    )
                    
                    if earlier_dist - later_dist > 40 and later_dist < 60:
                        return True
        except Exception:
            pass
        
        return False