"""
Advanced gait and pose analyzer for security/surveillance applications.
Detects suspicious behavioral patterns through walking style and body posture analysis.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List, Tuple, Optional
import numpy as np


class AdvancedGaitAnalyzer:
    """Comprehensive gait and pose pattern analyzer."""
    
    def __init__(self, cfg: Dict[str, Any] = None):
        self.cfg = cfg or {}
        
        # History tracking (frames)
        history_len = self.cfg.get('history_length', 90)  # ~3 seconds at 30fps
        self.position_history = defaultdict(lambda: deque(maxlen=history_len))
        self.velocity_history = defaultdict(lambda: deque(maxlen=history_len))
        self.ankle_history = defaultdict(lambda: deque(maxlen=history_len))
        self.arm_swing_history = defaultdict(lambda: deque(maxlen=history_len))
        self.head_orientation_history = defaultdict(lambda: deque(maxlen=history_len))
        self.posture_history = defaultdict(lambda: deque(maxlen=history_len))
        
        # Detection thresholds (configurable)
        self.thresholds = {
            'stop_start_pause_threshold': cfg.get('stop_start_pause', 0.3),  # speed ratio
            'zigzag_angle_threshold': cfg.get('zigzag_angle', 30),  # degrees
            'loop_distance_threshold': cfg.get('loop_distance', 50),  # pixels
            'stalking_distance_range': cfg.get('stalking_range', (30, 100)),  # pixels
            'group_proximity_threshold': cfg.get('group_proximity', 150),  # pixels
            'speed_change_threshold': cfg.get('speed_change', 2.0),  # ratio

            # Pose-specific thresholds and tuning
            'min_keypoint_confidence': cfg.get('min_keypoint_confidence', 0.30),
            'crouch_detection_threshold': cfg.get('crouch_detection_threshold', 0.6),
            'crouch_reference_fraction': cfg.get('crouch_reference_fraction', 0.25),
            'face_confidence_threshold': cfg.get('face_confidence_threshold', 0.30),
            'wrist_confidence_threshold': cfg.get('wrist_confidence_threshold', 0.30),
            'forward_lean_px': cfg.get('forward_lean_px', -20),
            'arm_extension_px': cfg.get('arm_extension_px', 30),
            'elbow_shoulder_y_px': cfg.get('elbow_shoulder_y_px', 20),
            'arms_raised_px': cfg.get('arms_raised_px', 30),
            'distress_shoulder_hip_px': cfg.get('distress_shoulder_hip_px', 40),
            'distress_hand_torso_px': cfg.get('distress_hand_torso_px', 50),
        }
    
    def analyze_gait(self, track_id: int, keypoint_sequence: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Comprehensive gait analysis across multiple frames.
        
        Args:
            track_id: Person identifier
            keypoint_sequence: List of dicts with 'keypoints', 'bbox', 'frame_num'
        
        Returns:
            Dict with gait_type, anomaly_score, behaviors list
        """
        if len(keypoint_sequence) < 10:
            return {'gait_type': 'insufficient_data', 'anomaly_score': 0.0, 'behaviors': []}
        
        # Extract metrics
        metrics = self._extract_gait_metrics(keypoint_sequence)
        
        # Detect patterns
        behaviors = []
        scores = []
        
        # Stop-start gait
        if metrics['stop_start_score'] > 0.4:
            behaviors.append('stop_start')
            scores.append(metrics['stop_start_score'])
        
        # Erratic path
        if metrics['path_deviation'] > 0.5:
            behaviors.append('erratic_path')
            scores.append(metrics['path_deviation'])
        
        # Wide-legged gait
        if metrics['leg_spread'] > 0.6:
            behaviors.append('wide_legged')
            scores.append(metrics['leg_spread'])
        
        # Hesitant steps
        if metrics['hesitation_score'] > 0.5:
            behaviors.append('hesitant')
            scores.append(metrics['hesitation_score'])
        
        # Crouched/sneak gait
        if metrics['crouch_score'] > 0.6:
            behaviors.append('sneak_gait')
            scores.append(metrics['crouch_score'])
        
        # Asymmetric gait (injury/weapon)
        if metrics['asymmetry'] > 0.4:
            behaviors.append('asymmetric_stride')
            scores.append(metrics['asymmetry'])
        
        # Loop pattern
        if metrics['loop_detected']:
            behaviors.append('loop_gait')
            scores.append(0.8)
        
        # Determine overall gait type
        gait_type = self._classify_gait_type(behaviors, metrics)
        anomaly_score = max(scores) if scores else 0.0
        
        return {
            'gait_type': gait_type,
            'anomaly_score': anomaly_score,
            'behaviors': behaviors,
            'metrics': metrics
        }
    
    def analyze_pose(self, keypoints: np.ndarray, frame_num: int = 0) -> Dict[str, Any]:
        """
        Single-frame pose analysis for threatening/suspicious stances.
        
        Args:
            keypoints: (17, 3) array [x, y, confidence]
            frame_num: Current frame number
        
        Returns:
            Dict with pose_type, threat_level, indicators list
        """
        if keypoints is None or keypoints.shape[0] != 17:
            return {'pose_type': 'unknown', 'threat_level': 0.0, 'indicators': []}
        
        indicators = []
        threat_scores = []
        
        # Face concealment detection
        face_concealed = self._detect_face_concealment(keypoints)
        if face_concealed:
            indicators.append('face_concealed')
            threat_scores.append(0.7)
        
        # Hands in pockets/concealment
        hands_hidden = self._detect_hands_hidden(keypoints)
        if hands_hidden:
            indicators.append('hands_hidden')
            threat_scores.append(0.5)
        
        # Aggressive stance
        aggressive_score = self._detect_aggressive_stance(keypoints)
        if aggressive_score > 0.6:
            indicators.append('aggressive_stance')
            threat_scores.append(aggressive_score)
        
        # Crouching/ducking
        crouch_score = self._detect_crouching(keypoints)
        if crouch_score > self.thresholds['crouch_detection_threshold']:
            indicators.append('crouching')
            threat_scores.append(crouch_score * 0.6)
        
        # Arms raised (striking/weapon)
        arms_raised = self._detect_arms_raised(keypoints)
        if arms_raised:
            indicators.append('arms_raised')
            threat_scores.append(0.9)
        
        # Distress posture
        distress_score = self._detect_distress(keypoints)
        if distress_score > 0.6:
            indicators.append('distress')
            threat_scores.append(distress_score * 0.4)  # Lower threat, needs help
        
        # Classify overall pose
        pose_type = self._classify_pose_type(indicators, keypoints)
        threat_level = max(threat_scores) if threat_scores else 0.0
        
        return {
            'pose_type': pose_type,
            'threat_level': threat_level,
            'indicators': indicators
        }
    
    def analyze_group_behavior(self, tracks_dict: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Multi-person interaction analysis.
        
        Args:
            tracks_dict: {track_id: {'keypoints', 'bbox', 'position'}}
        
        Returns:
            Dict with group_behavior, coordination_score, formation_type
        """
        if len(tracks_dict) < 2:
            return {'group_behavior': 'none', 'coordination_score': 0.0}
        
        positions = []
        track_ids = []
        for tid, data in tracks_dict.items():
            bbox = data.get('bbox')
            if bbox:
                # Get center of bbox
                x, y, w, h = bbox
                positions.append([x + w/2, y + h/2])
                track_ids.append(tid)
        
        if len(positions) < 2:
            return {'group_behavior': 'none', 'coordination_score': 0.0}
        
        positions = np.array(positions)
        
        # Tight clustering
        distances = self._compute_pairwise_distances(positions)
        avg_distance = np.mean(distances)
        
        behaviors = []
        
        # Tight group formation
        if avg_distance < self.thresholds['group_proximity_threshold']:
            behaviors.append('tight_formation')
        
        # Linear formation (blocking)
        linearity = self._detect_linear_formation(positions)
        if linearity > 0.7:
            behaviors.append('blocking_formation')
        
        # Circle formation (surrounding)
        circularity = self._detect_circle_formation(positions)
        if circularity > 0.6:
            behaviors.append('surrounding_formation')
        
        # Stalking pattern (one following another)
        stalking = self._detect_stalking_pattern(tracks_dict)
        if stalking:
            behaviors.append('stalking_pattern')
        
        coordination_score = len(behaviors) * 0.3
        group_behavior = behaviors[0] if behaviors else 'dispersed'
        
        return {
            'group_behavior': group_behavior,
            'coordination_score': min(1.0, coordination_score),
            'behaviors': behaviors,
            'group_size': len(positions)
        }
    
    # ==================== PRIVATE HELPER METHODS ====================
    
    def _extract_gait_metrics(self, seq: List[Dict[str, Any]]) -> Dict[str, float]:
        """Extract all gait-related metrics from keypoint sequence."""
        metrics = {}
        
        # Extract positions over time
        centers = []
        velocities = []
        ankle_positions_l = []
        ankle_positions_r = []
        shoulder_hip_dists = []
        
        for i, entry in enumerate(seq):
            k = entry.get('keypoints')
            if k is None:
                continue
            
            # Center of mass (hips midpoint)
            try:
                hip_center = (k[11][:2] + k[12][:2]) / 2
                centers.append(hip_center)
                
                # Velocity
                if i > 0 and len(centers) > 1:
                    vel = np.linalg.norm(centers[-1] - centers[-2])
                    velocities.append(vel)
                
                # Ankles
                ankle_positions_l.append(k[15][:2])
                ankle_positions_r.append(k[16][:2])
                
                # Shoulder-hip distance (crouch detection)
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
        
        # Leg spread (wide-legged gait)
        if len(ankle_positions_l) > 5:
            spreads = []
            for l, r in zip(ankle_positions_l, ankle_positions_r):
                spread = np.linalg.norm(l - r)
                spreads.append(spread)
            avg_spread = np.mean(spreads)
            metrics['leg_spread'] = min(1.0, avg_spread / 100.0)
        else:
            metrics['leg_spread'] = 0.0
        
        # Hesitation (forward-backward motion)
        if len(centers) > 15:
            forward_backward = 0
            for i in range(2, len(centers)):
                v1 = centers[i-1] - centers[i-2]
                v2 = centers[i] - centers[i-1]
                if np.dot(v1, v2) < 0:  # Direction reversal
                    forward_backward += 1
            metrics['hesitation_score'] = forward_backward / max(1, len(centers) - 2)
        else:
            metrics['hesitation_score'] = 0.0
        
        # Crouch score (normalize by estimated person height when possible)
        if len(shoulder_hip_dists) > 0:
            avg_sh_dist = np.mean(shoulder_hip_dists)
            # estimate average person height across seq where available
            if len(person_heights := [h for h in getattr(self, '_last_person_heights', [])]) > 0:
                mean_height = np.mean(person_heights)
            else:
                mean_height = 80.0
            # Reference fraction expected for shoulder->hip (person-height fraction)
            ref_frac = self.thresholds.get('crouch_reference_fraction', 0.25)
            # Normalized - lower shoulder-hip relative to height increases score
            normalized = avg_sh_dist / max(1.0, mean_height * ref_frac)
            metrics['crouch_score'] = max(0.0, 1.0 - normalized)
        else:
            metrics['crouch_score'] = 0.0
        
        # Asymmetry (ankle movement range)
        if len(ankle_positions_l) > 5 and len(ankle_positions_r) > 5:
            l_range = np.max([p[0] for p in ankle_positions_l]) - np.min([p[0] for p in ankle_positions_l])
            r_range = np.max([p[0] for p in ankle_positions_r]) - np.min([p[0] for p in ankle_positions_r])
            metrics['asymmetry'] = abs(l_range - r_range) / max(1.0, max(l_range, r_range))
        else:
            metrics['asymmetry'] = 0.0
        
        # Loop detection (returns to same area)
        metrics['loop_detected'] = self._detect_loop_pattern(centers)
        
        return metrics
    
    def _detect_loop_pattern(self, centers: List[np.ndarray]) -> bool:
        """Detect if person returns to same location repeatedly."""
        if len(centers) < 30:
            return False
        
        # Check if current position is close to any earlier position
        current = centers[-1]
        for i in range(len(centers) - 20):  # At least 20 frames ago
            past = centers[i]
            dist = np.linalg.norm(current - past)
            if dist < self.thresholds['loop_distance_threshold']:
                return True
        return False
    
    def _detect_face_concealment(self, k: np.ndarray) -> bool:
        """Detect if face keypoints have low confidence (hidden)."""
        # Face keypoints: 0-4 (nose, eyes, ears)
        face_conf = k[0:5, 2]
        return np.mean(face_conf) < self.thresholds['face_confidence_threshold']
    
    def _detect_hands_hidden(self, k: np.ndarray) -> bool:
        """Detect if wrist keypoints have low confidence."""
        # Wrists: 9 (left), 10 (right)
        wrist_conf = [k[9, 2], k[10, 2]]
        return np.mean(wrist_conf) < self.thresholds['wrist_confidence_threshold']
    
    def _detect_aggressive_stance(self, k: np.ndarray) -> float:
        """Detect forward lean, raised arms, clenched fists indicators."""
        score = 0.0
        
        try:
            # Forward lean: shoulders ahead of hips (use configurable px)
            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            lean = shoulders[1] - hips[1]  # Negative = leaning forward
            if lean < self.thresholds['forward_lean_px']:
                score += 0.4

            # Arms extended forward
            left_arm_ext = k[9][0] - k[5][0]  # Wrist ahead of shoulder
            right_arm_ext = k[10][0] - k[6][0]
            if left_arm_ext > self.thresholds['arm_extension_px'] or right_arm_ext > self.thresholds['arm_extension_px']:
                score += 0.3

            # Elbows at shoulder height (strike preparation)
            left_elbow_y = k[7][1]
            right_elbow_y = k[8][1]
            shoulder_y = (k[5][1] + k[6][1]) / 2
            if abs(left_elbow_y - shoulder_y) < self.thresholds['elbow_shoulder_y_px'] or abs(right_elbow_y - shoulder_y) < self.thresholds['elbow_shoulder_y_px']:
                score += 0.3
                
        except Exception:
            pass
        
        return min(1.0, score)
    
    def _detect_crouching(self, k: np.ndarray) -> float:
        """Detect crouched posture."""
        try:
            # Confidence gating
            min_conf = self.thresholds.get('min_keypoint_confidence', 0.30)
            confs = [k[i, 2] for i in (5,6,11,12,13,14)]
            if np.mean(confs) < min_conf:
                return 0.0

            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            knees = (k[13][:2] + k[14][:2]) / 2

            # Vertical distances
            shoulder_hip = abs(shoulders[1] - hips[1])
            hip_knee = abs(hips[1] - knees[1])

            # Estimate person height from keypoints (robust to missing parts)
            ys = [kp[1] for kp in k[:, :3] if kp[2] > min_conf]
            if ys:
                person_height = max(1.0, max(ys) - min(ys))
            else:
                person_height = max(1.0, shoulder_hip + hip_knee)

            # Normalize distances by person height
            shoulder_hip_norm = shoulder_hip / person_height
            hip_knee_norm = hip_knee / person_height if person_height > 0 else hip_knee

            # Use normalized ratio; smaller shoulder->hip relative to hip->knee increases crouch score
            ratio = shoulder_hip_norm / max(0.01, hip_knee_norm)
            score = max(0.0, 1.0 - ratio)

            # Store person_height for sequence-level metrics if needed
            if not hasattr(self, '_last_person_heights'):
                self._last_person_heights = deque(maxlen=50)
            self._last_person_heights.append(person_height)

            return float(min(1.0, score))
        except Exception:
            return 0.0
    
    def _detect_arms_raised(self, k: np.ndarray) -> bool:
        """Detect arms raised above shoulders."""
        try:
            shoulder_y = (k[5][1] + k[6][1]) / 2
            left_wrist_y = k[9][1]
            right_wrist_y = k[10][1]

            # Arms raised if wrists above shoulders (configurable offset)
            return left_wrist_y < shoulder_y - self.thresholds['arms_raised_px'] or right_wrist_y < shoulder_y - self.thresholds['arms_raised_px']
        except Exception:
            return False
    
    def _detect_distress(self, k: np.ndarray) -> float:
        """Detect distress postures (slumped, clutching body)."""
        score = 0.0
        
        try:
            # Slumped: shoulders very low
            shoulders = (k[5][:2] + k[6][:2]) / 2
            hips = (k[11][:2] + k[12][:2]) / 2
            vertical_dist = abs(shoulders[1] - hips[1])
            if vertical_dist < self.thresholds['distress_shoulder_hip_px']:
                score += 0.5

            # Hands near torso (clutching)
            torso_center = (shoulders + hips) / 2
            left_hand = k[9][:2]
            right_hand = k[10][:2]
            l_dist = np.linalg.norm(left_hand - torso_center)
            r_dist = np.linalg.norm(right_hand - torso_center)
            if l_dist < self.thresholds['distress_hand_torso_px'] or r_dist < self.thresholds['distress_hand_torso_px']:
                score += 0.3
                
        except Exception:
            pass
        
        return min(1.0, score)
    
    def _classify_gait_type(self, behaviors: List[str], metrics: Dict) -> str:
        """Classify overall gait category."""
        if not behaviors:
            return 'normal'
        
        # Priority classification
        if 'sneak_gait' in behaviors:
            return 'criminal_evasive'
        if 'loop_gait' in behaviors:
            return 'suspicious_loitering'
        if 'stop_start' in behaviors and 'erratic_path' in behaviors:
            return 'evasive_surveillance'
        if 'hesitant' in behaviors:
            return 'suspicious_hesitant'
        if 'wide_legged' in behaviors:
            return 'suspicious_concealment'
        if 'asymmetric_stride' in behaviors:
            return 'injured_or_carrying'
        
        return 'anomalous'
    
    def _classify_pose_type(self, indicators: List[str], k: np.ndarray) -> str:
        """Classify overall pose category."""
        if not indicators:
            return 'neutral'

        # High-priority single indicators
        if 'arms_raised' in indicators or 'aggressive_stance' in indicators:
            return 'threatening'
        if 'face_concealed' in indicators and 'hands_hidden' in indicators:
            return 'highly_suspicious'
        if 'distress' in indicators:
            return 'emergency'

        # Multi-indicator cases are more actionable when described explicitly
        if len(indicators) >= 2:
            # If crouching + other indicators, emphasize crouching combination
            if 'crouching' in indicators:
                return 'suspicious_crouching_multiple'
            return 'suspicious_multiple_factors'

        # Single-indicator cases (preserve crouching as a distinct alert)
        single = indicators[0]
        if single == 'crouching':
            return 'suspicious_crouching'
        if single == 'face_concealed':
            return 'suspicious_face_concealment'
        if single == 'hands_hidden':
            return 'suspicious_hands_hidden'

        # Default fallback
        return 'neutral'

    # ----------------- Temporal history utilities -----------------
    def update_track_history(self, track_id: int, keypoints: Optional[np.ndarray], bbox: Optional[Tuple[float, float, float, float]] = None, frame_num: Optional[int] = None):
        """
        Populate per-track history deques for temporal analysis.

        Stores:
          - position_history[track_id]: deque of {'pos': np.array([x,y]), 'frame': frame}
          - velocity_history[track_id]: deque of {'v': float, 'frame': frame}
          - ankle_history[track_id]: deque of {'left': np.array, 'right': np.array, 'frame': frame}
          - arm_swing_history[track_id]: deque of {'left': np.array, 'right': np.array, 'frame': frame}
        """
        # lazy-init if removed earlier
        if not hasattr(self, 'position_history'):
            history_len = self.cfg.get('history_length', 90)
            self.position_history = defaultdict(lambda: deque(maxlen=history_len))
            self.velocity_history = defaultdict(lambda: deque(maxlen=history_len))
            self.ankle_history = defaultdict(lambda: deque(maxlen=history_len))
            self.arm_swing_history = defaultdict(lambda: deque(maxlen=history_len))

        pos = None
        # Try robust hip center from keypoints
        if keypoints is not None and getattr(keypoints, 'shape', None) and keypoints.shape[0] == 17:
            try:
                hip_l = keypoints[11]
                hip_r = keypoints[12]
                if (hip_l[2] + hip_r[2]) / 2.0 > self.thresholds.get('min_keypoint_confidence', 0.3):
                    pos = (hip_l[:2] + hip_r[:2]) / 2.0
            except Exception:
                pos = None

        # Fallback to bbox center
        if pos is None and bbox is not None:
            x, y, w, h = bbox
            pos = np.array([x + w / 2.0, y + h / 2.0], dtype=float)

        if pos is not None:
            entry = {'pos': np.array(pos, dtype=float), 'frame': frame_num}
            self.position_history[track_id].append(entry)

            # compute velocity using last two positions
            hist = self.position_history[track_id]
            if len(hist) >= 2:
                p_prev = hist[-2]['pos']
                p_curr = hist[-1]['pos']
                dt = 1.0
                if hist[-1].get('frame') is not None and hist[-2].get('frame') is not None:
                    dt = max(1e-3, hist[-1]['frame'] - hist[-2]['frame'])
                v = float(np.linalg.norm(p_curr - p_prev) / dt)
                self.velocity_history[track_id].append({'v': v, 'frame': frame_num})
            else:
                self.velocity_history[track_id].append({'v': 0.0, 'frame': frame_num})
            # Optional debug logging
            try:
                if self.cfg.get('debug_history', False):
                    print(f"[AdvancedGaitAnalyzer] update_track_history: tid={track_id} pos={pos} frame={frame_num}")
            except Exception:
                pass

        # ankles and arm swing
        if keypoints is not None and getattr(keypoints, 'shape', None) and keypoints.shape[0] == 17:
            try:
                left_ankle = keypoints[15][:2].astype(float)
                right_ankle = keypoints[16][:2].astype(float)
                self.ankle_history[track_id].append({'left': left_ankle, 'right': right_ankle, 'frame': frame_num})
            except Exception:
                pass

            try:
                left_wrist = keypoints[9][:2].astype(float)
                right_wrist = keypoints[10][:2].astype(float)
                left_shoulder = keypoints[5][:2].astype(float)
                right_shoulder = keypoints[6][:2].astype(float)
                left_swing = left_wrist - left_shoulder
                right_swing = right_wrist - right_shoulder
                self.arm_swing_history[track_id].append({'left': left_swing, 'right': right_swing, 'frame': frame_num})
            except Exception:
                pass

    def _detect_sudden_sprint(self, track_id: int, window: int = 5) -> bool:
        """
        Detect abrupt increases in velocity (sudden sprint/run) using velocity_history.

        Returns True when the latest velocity exceeds median(baseline) * speed_change_threshold
        and is above an absolute minimum velocity to avoid noise-triggering.
        """
        vh = self.velocity_history.get(track_id)
        if not vh or len(vh) < 3:
            return False

        vals = np.array([entry['v'] for entry in list(vh)[-window:]], dtype=float)
        if vals.size < 3:
            return False

        baseline = float(np.median(vals[:-1]))
        current = float(vals[-1])
        thr = float(self.thresholds.get('speed_change_threshold', 2.0))
        abs_min = float(self.cfg.get('min_sprint_velocity_px', 8.0))

        if baseline < 1e-3:
            return current > max(abs_min, thr)

        if current > max(abs_min, baseline * thr):
            return True
        return False

    def map_label_to_legacy(self, label: str) -> str:
        """
        Map new detailed labels to legacy (generic) labels for backward compatibility.

        Example mappings:
          'suspicious_crouching' -> 'suspicious'
          'suspicious_multiple_factors' -> 'suspicious'
        """
        mapping = {
            'suspicious_crouching': 'suspicious',
            'suspicious_face_concealment': 'suspicious',
            'suspicious_hands_hidden': 'suspicious',
            'suspicious_multiple_factors': 'suspicious',
            'suspicious_crouching_multiple': 'suspicious'
        }
        return mapping.get(label, label)
    
    def _compute_pairwise_distances(self, positions: np.ndarray) -> np.ndarray:
        """Compute distances between all pairs of positions."""
        n = len(positions)
        distances = []
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(positions[i] - positions[j])
                distances.append(dist)
        return np.array(distances) if distances else np.array([])
    
    def _detect_linear_formation(self, positions: np.ndarray) -> float:
        """Detect if people form a line (blocking behavior)."""
        if len(positions) < 3:
            return 0.0
        
        # Fit line and measure deviation
        from numpy.linalg import svd
        centered = positions - np.mean(positions, axis=0)
        _, _, vh = svd(centered)
        primary_axis = vh[0]
        
        # Project points onto line and measure perpendicular distances
        projections = centered @ primary_axis[:, np.newaxis]
        reconstructed = projections @ primary_axis[np.newaxis, :]
        deviations = np.linalg.norm(centered - reconstructed, axis=1)
        
        # Lower deviation = more linear
        avg_deviation = np.mean(deviations)
        return max(0.0, 1.0 - avg_deviation / 50.0)
    
    def _detect_circle_formation(self, positions: np.ndarray) -> float:
        """Detect if people surround a center point."""
        if len(positions) < 4:
            return 0.0
        
        center = np.mean(positions, axis=0)
        distances = [np.linalg.norm(p - center) for p in positions]
        std_dev = np.std(distances)
        mean_dist = np.mean(distances)
        
        # Low variance in distances = circular
        circularity = 1.0 - min(1.0, std_dev / max(1, mean_dist))
        return circularity
    
    def _detect_stalking_pattern(self, tracks_dict: Dict[int, Dict]) -> bool:
        """Detect if one person maintains fixed distance behind another."""
        # Would need historical position tracking
        # Placeholder: check if any two people are in stalking distance range
        positions = []
        for data in tracks_dict.values():
            bbox = data.get('bbox')
            if bbox:
                x, y, w, h = bbox
                positions.append([x + w/2, y + h/2])
        
        if len(positions) < 2:
            return False
        
        positions = np.array(positions)
        distances = self._compute_pairwise_distances(positions)
        
        min_dist, max_dist = self.thresholds['stalking_distance_range']
        stalking_distances = distances[(distances >= min_dist) & (distances <= max_dist)]
        
        return len(stalking_distances) > 0