
"""
Advanced gait and pose analyzer for security/surveillance applications.
Detects suspicious behavioral patterns through walking style and body posture analysis.
"""
from collections import defaultdict, deque
from typing import Dict, Any, List, Tuple, Optional
import numpy as np


class AdvancedGaitAnalyzer:
    """Comprehensive gait and pose pattern analyzer."""
    
    def __init__(self, cfg: Dict[str, Any] = None, external_gait_classifier=None):
        """
        Args:
            cfg: Configuration dictionary for gait analysis.
            external_gait_classifier: Callable or object implementing the OpenGait API.
                Expected signature:
                    external_gait_classifier(track_id: int, keypoint_sequence: List[np.ndarray]) -> Dict
                Where keypoint_sequence is a list of np.ndarray (shape [17,3] or [17,2]) for each frame.
                The returned dict should include at least:
                    - 'label': str (gait class, e.g. 'normal', 'abnormal', 'limping', etc.)
                    - 'score': float (confidence or anomaly score)
                    - Optionally, other metadata (features, raw logits, etc.)
        """
        self.cfg = cfg or {}
        # Optional external gait classifier (e.g., OpenGait)
        self.external_gait_classifier = external_gait_classifier
        # Debug: print which gait classification model is being used
        if self.external_gait_classifier is not None:
            model_name = getattr(self.external_gait_classifier, 'model_name', None)
            if model_name:
                print(f"[AdvancedGaitAnalyzer] Using gait classification model: {model_name}")
            else:
                print(f"[AdvancedGaitAnalyzer] Using external gait classifier: {type(self.external_gait_classifier).__name__}")
        # History tracking (frames)
        history_len = self.cfg.get('history_length', 90)  # ~3 seconds at 30fps
        self.position_history = defaultdict(lambda: deque(maxlen=history_len))
        self.velocity_history = defaultdict(lambda: deque(maxlen=history_len))
        self.ankle_history = defaultdict(lambda: deque(maxlen=history_len))
        self.arm_swing_history = defaultdict(lambda: deque(maxlen=history_len))
        self.head_orientation_history = defaultdict(lambda: deque(maxlen=history_len))
        self.posture_history = defaultdict(lambda: deque(maxlen=history_len))
        # Detection thresholds 
        self.thresholds = {
            'stop_start_pause_threshold': cfg.get('stop_start_pause', 0.3),  # speed ratio
            'zigzag_angle_threshold': cfg.get('zigzag_angle', 30),  # degrees
            'loop_distance_threshold': cfg.get('loop_distance', 50),  # pixels
            'stalking_distance_range': cfg.get('stalking_range', (30, 100)),  # pixels
            'group_proximity_threshold': cfg.get('group_proximity', 150),  # pixels
            'speed_change_threshold': cfg.get('speed_change', 2.0),  # ratio
            
            # Camera avoidance / edge hugging
            'camera_avoidance_angle_deg': cfg.get('camera_avoidance_angle_deg', 50),
            'edge_margin_px': cfg.get('edge_margin_px', 100),
            'min_edge_fraction': cfg.get('min_edge_fraction', 0.6),
            # Pose-specific thresholds and tuning
            'min_keypoint_confidence': cfg.get('min_keypoint_confidence', 0.50),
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
    def analyze_all(self, track_id: int, keypoint_sequence: List[Dict[str, Any]], current_keypoints: np.ndarray = None, frame_num: int = 0, group_tracks: Optional[Dict[int, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Unified analysis: gait, pose, and group behavior.
        Returns a dict with all results for rule mapping.
        Args:
            track_id: Person identifier
            keypoint_sequence: List of dicts with 'keypoints', 'bbox', 'frame_num'
            current_keypoints: np.ndarray (17, 3) for current frame
            frame_num: Current frame number
            group_tracks: Optional dict of all tracks for group analysis
        Returns:
            Dict with gait, pose, group, and classifier results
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
        Comprehensive gait analysis across multiple frames.
        Integrates external gait classifier (e.g., OpenGait) if provided.

        Args:
            track_id: Person identifier
            keypoint_sequence: List of dicts with 'keypoints', 'bbox', 'frame_num'

        Returns:
            Dict with gait_type, anomaly_score, behaviors list, and classifier_result if available
        """
        if len(keypoint_sequence) < 10:
            return {'gait_type': 'insufficient_data', 'anomaly_score': 0.0, 'behaviors': []}

        # Extract metrics
        metrics = self._extract_gait_metrics(keypoint_sequence)

        # Normal gait detection (baseline reference) — compute a normality score
        try:
            normality_score = self._detect_normal_gait(metrics, keypoint_sequence)
        except Exception:
            normality_score = 0.0
        metrics['normality_score'] = float(normality_score)
        # Suspicious composite score (combined suspicious gait indicators)
        try:
            suspicious_score = self._compute_suspicious_score(metrics, [])
        except Exception:
            suspicious_score = 0.0
        metrics['suspicious_score'] = float(suspicious_score)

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
        # Crouched/sneak gait (improved): combine crouch_score with slow, low-stride, hesitation
        sneak_score = float(self._compute_sneak_score(metrics, seq=keypoint_sequence))
        if sneak_score > 0.45:
            behaviors.append('sneak_gait')
            scores.append(sneak_score)

        # Asymmetric gait (injury/weapon)
        if metrics['asymmetry'] > 0.4:
            behaviors.append('asymmetric_stride')
            scores.append(metrics['asymmetry'])

        # Stumbling / unstable gait
        if metrics.get('stumble_score', 0.0) > 0.5:
            behaviors.append('stumbling')
            scores.append(metrics['stumble_score'])

        # Loop pattern
        if metrics['loop_detected']:
            behaviors.append('loop_gait')
            scores.append(0.8)

        # Camera avoidance gait (head pose vs motion, edge preference)
        if metrics.get('camera_avoidance_score', 0.0) > 0.5:
            behaviors.append('camera_avoidance')
            scores.append(metrics['camera_avoidance_score'])

        # Running while glancing back
        if metrics.get('glance_back_score', 0.0) > 0.4:
            behaviors.append('running_glancing_back')
            scores.append(metrics['glance_back_score'])

        # Sudden sprint from stillness / abrupt run
        try:
            if self._detect_sudden_sprint(track_id):
                behaviors.append('sudden_sprint')
                scores.append(0.9)
        except Exception:
            pass

        # update suspicious score now that behaviors are known
        try:
            metrics['suspicious_score'] = float(self._compute_suspicious_score(metrics, behaviors))
        except Exception:
            metrics['suspicious_score'] = float(metrics.get('suspicious_score', 0.0))

        # --- External gait classifier integration (OpenGait) ---
        classifier_result = None
        classifier_label = None
        classifier_score = None
        if self.external_gait_classifier is not None:
            try:
                kp_seq = [entry['keypoints'] for entry in keypoint_sequence if entry.get('keypoints') is not None]
                classifier_result = self.external_gait_classifier(track_id, kp_seq)
                if isinstance(classifier_result, dict):
                    classifier_label = classifier_result.get('label')
                    classifier_score = classifier_result.get('score')
            except Exception as e:
                classifier_result = {'error': str(e)}

        # Use classifier label if it is detailed enough, else fallback to rule-based
        # Consider classifier label detailed if it's not generic (normal/abnormal)
        detailed_labels = {'criminal_evasive', 'suspicious_loitering', 'evasive_surveillance',
                          'suspicious_hesitant', 'suspicious_concealment', 'injured_or_carrying', 'anomalous'}
        gait_type = None
        if classifier_label and classifier_label not in {'normal', 'abnormal', 'unknown', ''}:
            gait_type = classifier_label
        elif classifier_label and classifier_label in detailed_labels:
            gait_type = classifier_label
        else:
            # If sequence strongly matches normal gait and no suspicious behaviors -> normal
            if metrics.get('normality_score', 0.0) > 0.7 and not behaviors and (classifier_label in (None, 'normal', 'unknown')):
                gait_type = 'normal'
            else:
                # If suspicious composite score is high, use rule-based classifier to pick a suspicious subtype
                if metrics.get('suspicious_score', 0.0) > 0.5:
                    gait_type = self._classify_gait_type(behaviors, metrics)
                else:
                    gait_type = self._classify_gait_type(behaviors, metrics)

        anomaly_score = max(scores) if scores else 0.0
        result = {
            'gait_type': gait_type,
            'anomaly_score': anomaly_score,
            'behaviors': behaviors,
            'metrics': metrics
        }
        if classifier_result is not None:
            result['classifier_result'] = classifier_result
        return result
    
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
        
        # Check Body Orientation (Emergency)
        orientation = self._detect_body_orientation_state(keypoints)
        if orientation == 'lying_motionless':
            indicators.append('lying_motionless')
            threat_scores.append(0.95)  # High emergency
        elif orientation == 'crawling':
            indicators.append('crawling')
            threat_scores.append(0.85)

        # Check Phone Use (Neutral)
        if self._detect_phone_use(keypoints):
            indicators.append('phone_use')
            # Phone use reduces threat score of other minor indicators
        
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
            threat_scores.append(distress_score * 0.8)  # covers clutching chest/head
        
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
        # Directional alignment check (are group members moving in the same direction?)
        alignment_score = 0.0
        try:
            dirs = []
            window_dir = 5
            for tid in track_ids:
                hist = list(self.position_history.get(tid, []))
                if len(hist) >= 2:
                    # use displacement over window_dir frames when available
                    seq = hist[-window_dir:] if len(hist) >= window_dir else hist
                    if len(seq) >= 2:
                        vec = seq[-1]['pos'] - seq[0]['pos']
                        norm = np.linalg.norm(vec)
                        if norm > 1e-3:
                            dirs.append(vec / norm)
            if len(dirs) >= 2:
                dots = []
                for i in range(len(dirs)):
                    for j in range(i+1, len(dirs)):
                        dots.append(np.dot(dirs[i], dirs[j]))
                if dots:
                    alignment_score = float(np.mean(dots))
                    # normalize to [0..1]
                    alignment_score = max(0.0, min(1.0, (alignment_score + 1.0) / 2.0))
        except Exception:
            alignment_score = 0.0
        
        behaviors = []
        
        # Tight group formation
        if avg_distance < self.thresholds['group_proximity_threshold']:
            behaviors.append('tight_formation')
            # If members also move in a coordinated, aligned way, mark coordinated tight formation
            if alignment_score > 0.6:
                behaviors.append('tight_coordinated_formation')
        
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

        # Decoy detection: one person loiters while another approaches rapidly
        decoy = self._detect_decoy_pattern(tracks_dict)
        if decoy:
            behaviors.append('decoy_gait')
        
        # coordination score combines number of behaviors and alignment
        coordination_score = len(behaviors) * 0.25 + alignment_score * 0.4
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

        # Stumble / instability score (velocity jerks and irregularity)
        try:
            if len(velocities) > 5:
                vel_arr = np.array(velocities, dtype=float)
                jerk = np.mean(np.abs(np.diff(vel_arr)))
                mean_v = max(1e-3, np.mean(vel_arr))
                stumble_norm = min(1.0, (jerk / mean_v))
                metrics['stumble_score'] = float(stumble_norm)
            else:
                metrics['stumble_score'] = 0.0
        except Exception:
            metrics['stumble_score'] = 0.0
        
        # Loop detection (returns to same area)
        metrics['loop_detected'] = self._detect_loop_pattern(centers)

        # Camera avoidance detection: head orientation vs motion + edge/shadow preference
        try:
            head_angles = []
            for i, entry in enumerate(seq):
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    nose = np.array(k[0][:2], dtype=float)
                    shoulders = (np.array(k[5][:2], dtype=float) + np.array(k[6][:2], dtype=float)) / 2.0
                    head_vec = nose - shoulders
                    if i > 0 and i < len(centers):
                        motion_vec = centers[i] - centers[i-1]
                        if np.linalg.norm(motion_vec) > 1e-3 and np.linalg.norm(head_vec) > 1e-3:
                            cos_angle = np.dot(head_vec, motion_vec) / (np.linalg.norm(head_vec) * np.linalg.norm(motion_vec))
                            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0)) * 180.0 / np.pi
                            head_angles.append(angle)
                except Exception:
                    continue

            if head_angles:
                # Fraction of frames where head orientation deviates strongly from motion direction
                thr = float(self.thresholds.get('camera_avoidance_angle_deg', 50))
                bad = sum(1 for a in head_angles if a > thr)
                head_avoid_frac = bad / float(len(head_angles))

                # Glancing back detection: angles near 180deg (looking opposite motion)
                glance_count = sum(1 for a in head_angles if a > 120)
                glance_frac = glance_count / float(len(head_angles))
            else:
                head_avoid_frac = 0.0
                glance_frac = 0.0

            # Edge preference / shadow hugging (requires frame size in cfg)
            edge_frac = 0.0
            frame_w, frame_h = self.cfg.get('frame_size', (None, None))
            margin = float(self.thresholds.get('edge_margin_px', 100))
            if frame_w is not None and len(centers) > 0:
                near_edge = 0
                for c in centers:
                    if c[0] < margin or c[0] > (frame_w - margin) or c[1] < margin or c[1] > (frame_h - margin):
                        near_edge += 1
                edge_frac = near_edge / float(len(centers))

            # Composite camera avoidance score
            metrics['camera_avoidance_score'] = float(min(1.0, head_avoid_frac * 0.75 + edge_frac * 0.25))

            # Running while glancing back: require glance fraction + recent sudden speed increase
            try:
                glance_back_score = 0.0
                if glance_frac > 0.0:
                    # check recent speed behavior
                    min_sprint = float(self.cfg.get('min_sprint_velocity_px', 8.0))
                    recent_speed = np.mean(velocities[-3:]) if len(velocities) >= 3 else (np.mean(velocities) if velocities else 0.0)
                    baseline = np.median(velocities[:-1]) if len(velocities) > 3 else np.median(velocities) if velocities else 0.0
                    sudden = False
                    if recent_speed > max(min_sprint, baseline * 1.8):
                        sudden = True
                    # score is higher when glance fraction co-occurs with sudden speed
                    glance_back_score = float(min(1.0, glance_frac * (1.0 if sudden else 0.5)))
                metrics['glance_back_score'] = glance_back_score
            except Exception:
                metrics['glance_back_score'] = 0.0
            except Exception:
                metrics['glance_back_score'] = 0.0

            # Dragging gait detection: reduced stride and reduced arm swing may indicate carrying
            try:
                dragging_score = 0.0
                # compute average ankle movement per step
                if len(ankle_positions_l) > 5 and len(ankle_positions_r) > 5:
                    l_moves = [np.linalg.norm(ankle_positions_l[i] - ankle_positions_l[i-1]) for i in range(1, len(ankle_positions_l))]
                    r_moves = [np.linalg.norm(ankle_positions_r[i] - ankle_positions_r[i-1]) for i in range(1, len(ankle_positions_r))]
                    avg_stride = (np.mean(l_moves) + np.mean(r_moves)) / 2.0
                else:
                    avg_stride = 0.0

                # expected stride based on estimated height
                if len(person_heights := [h for h in getattr(self, '_last_person_heights', [])]) > 0:
                    mean_height = np.mean(person_heights)
                else:
                    mean_height = 80.0
                expected_stride = max(1.0, mean_height * 0.18)

                stride_factor = 1.0 - min(1.0, avg_stride / expected_stride) if expected_stride > 0 else 0.0

                # arm swing magnitude
                arm_swings = []
                # compute local arm swing average from sequence keypoints
                try:
                    swings = []
                    # attempt to derive swings from seq keypoints
                    for entry in seq:
                        k = entry.get('keypoints')
                        if k is None:
                            continue
                        try:
                            left_wrist = np.array(k[9][:2], dtype=float)
                            left_sh = np.array(k[5][:2], dtype=float)
                            right_wrist = np.array(k[10][:2], dtype=float)
                            right_sh = np.array(k[6][:2], dtype=float)
                            swings.append(np.linalg.norm(left_wrist - left_sh))
                            swings.append(np.linalg.norm(right_wrist - right_sh))
                        except Exception:
                            continue
                    if swings:
                        avg_swing = float(np.mean(swings))
                    else:
                        avg_swing = 0.0
                except Exception:
                    avg_swing = 0.0

                # normalize swing (expected swing ~ expected_stride*0.4)
                expected_swing = max(1.0, expected_stride * 0.4)
                swing_factor = 1.0 - min(1.0, avg_swing / expected_swing)

                # combine stride reduction and reduced arm swing
                dragging_score = float(min(1.0, 0.6 * stride_factor + 0.4 * swing_factor))
                metrics['dragging_score'] = dragging_score
            except Exception:
                metrics['dragging_score'] = 0.0

        except Exception:
            metrics['camera_avoidance_score'] = 0.0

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
    
    def _detect_phone_use(self, k: np.ndarray) -> bool:
        """
        Detect if a hand is raised near the ear/face (casual phone use).
        """
        try:
            # Threshold: pixel distance (normalized by head size would be better, but using raw approx)
            prox_thresh = self.thresholds.get('phone_proximity_px', 40.0)
            
            # Keypoints: Nose(0), LEye(1), REye(2), LEar(3), REar(4), LWrist(9), RWrist(10)
            # We check if a wrist is close to the corresponding ear or eye
            
            # Left side
            if k[9, 2] > 0.4 and (k[3, 2] > 0.4 or k[1, 2] > 0.4):
                target = k[3, :2] if k[3, 2] > 0.4 else k[1, :2]
                if np.linalg.norm(k[9, :2] - target) < prox_thresh:
                    return True
            
            # Right side
            if k[10, 2] > 0.4 and (k[4, 2] > 0.4 or k[2, 2] > 0.4):
                target = k[4, :2] if k[4, 2] > 0.4 else k[2, :2]
                if np.linalg.norm(k[10, :2] - target) < prox_thresh:
                    return True
                    
            return False
        except Exception:
            return False

    def _detect_body_orientation_state(self, k: np.ndarray) -> Optional[str]:
        """
        Determine if body is vertical (standing/sitting) or horizontal (lying/crawling).
        Returns: 'lying_motionless', 'crawling', or None (vertical).
        """
        try:
            # 1. Check Spine Angle (Mid-Hip to Mid-Shoulder)
            shoulders = (k[5, :2] + k[6, :2]) / 2
            hips = (k[11, :2] + k[12, :2]) / 2
            
            # Vector from hips to shoulders
            spine_vec = shoulders - hips
            if np.linalg.norm(spine_vec) < 10: 
                return None # Too compressed to tell

            # Angle relative to vertical (0 deg = upright)
            # vertical vec is [0, -1] (up in image space)
            spine_u = spine_vec / np.linalg.norm(spine_vec)
            angle = np.arccos(np.clip(np.dot(spine_u, [0, -1]), -1, 1)) * 180 / np.pi
            
            # If angle > 60 degrees, person is likely horizontal
            if angle > 60:
                # Distinguish crawling vs lying based on hand position
                # If wrists are low (near hip/knee Y-level), possibly crawling
                wrist_y = (k[9, 1] + k[10, 1]) / 2
                hip_y = hips[1]
                
                # If wrists are below hips (visually lower Y value) or similar level
                if wrist_y > (hip_y - 20): 
                    return 'crawling'
                return 'lying_motionless'
                
            return None
        except Exception:
            return None
    
    def _classify_gait_type(self, behaviors: List[str], metrics: Dict) -> str:
        """Classify overall gait category."""
        if not behaviors:
            return 'normal'
        
        # Priority classification
        # Emergency-level behaviors
        if 'stumbling' in behaviors or 'sudden_sprint' in behaviors or 'running_glancing_back' in behaviors:
            return 'emergency'
        # Criminal / evasive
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
        """Classify overall pose category into: Neutral, Suspicious, Emergency, Coordinated."""
        if not indicators:
            return 'Neutral'  # relaxed standing/sitting

        # 1. Emergency (Top Priority)
        emergency_triggers = {'lying_motionless', 'crawling', 'distress'}
        if any(ind in emergency_triggers for ind in indicators):
            # Detailed breakdown or generic 'Emergency'
            if 'lying_motionless' in indicators: 
                return 'Emergency: Lying Motionless'
            if 'crawling' in indicators: 
                return 'Emergency: Crawling'
            if 'distress' in indicators:
                return 'Emergency: Distress'

        # 2. Suspicious (High Priority)
        threatening_triggers = {'arms_raised', 'aggressive_stance', 'face_concealed'}
        if any(ind in threatening_triggers for ind in indicators):
            return 'Suspicious: Threatening'
        
        if 'crouching' in indicators:
            return 'Suspicious: Crouching'

        if 'hands_hidden' in indicators:
            return 'Suspicious: Concealed Hands'

        # 3. Neutral (Specific Actions)
        if 'phone_use' in indicators:
            return 'Neutral: Phone Use'

        # Default fallback
        return 'Neutral'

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

    def _compute_sneak_score(self, metrics: Dict[str, float], seq: List[Dict[str, Any]]) -> float:
        """Compute a sneak/crouched gait score combining posture and slow, careful steps."""
        try:
            crouch = float(metrics.get('crouch_score', 0.0))
            hes = float(metrics.get('hesitation_score', 0.0))
            leg_spread = float(metrics.get('leg_spread', 0.0))

            # average speed from recent velocities in stored histories if available
            # fallback to estimation from seq centers
            avg_v = 0.0
            if hasattr(self, 'velocity_history') and seq:
                # try to compute approximate velocity from keypoint sequence
                centers = []
                for entry in seq:
                    k = entry.get('keypoints')
                    if k is None:
                        continue
                    try:
                        hip_center = (np.array(k[11][:2], dtype=float) + np.array(k[12][:2], dtype=float)) / 2.0
                        centers.append(hip_center)
                    except Exception:
                        continue
                if len(centers) > 1:
                    speeds = [np.linalg.norm(centers[i] - centers[i-1]) for i in range(1, len(centers))]
                    avg_v = float(np.mean(speeds))

            # small avg_v (slow) increases sneak score
            slow_factor = 1.0 - min(1.0, avg_v / max(1e-3, (self.cfg.get('sneak_expected_stride_px', 10.0))))

            # leg spread small -> more likely to be sneak (tighter legs)
            leg_factor = 1.0 - leg_spread

            # combine: give weight to crouch and slowness and hesitation
            score = 0.5 * crouch + 0.25 * slow_factor + 0.15 * hes + 0.10 * leg_factor
            return max(0.0, min(1.0, float(score)))
        except Exception:
            return 0.0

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
        # Use per-track historical positions (if present in self.position_history) to detect
        # consistent trailing behavior over a short window.
        track_ids = list(tracks_dict.keys())
        if len(track_ids) < 2:
            return False

        window = 10
        min_dist, max_dist = self.thresholds.get('stalking_distance_range', (30, 100))

        for i in range(len(track_ids)):
            for j in range(len(track_ids)):
                if i == j:
                    continue
                tid_a = track_ids[i]
                tid_b = track_ids[j]

                hist_a = list(self.position_history.get(tid_a, []))
                hist_b = list(self.position_history.get(tid_b, []))

                # Need recent history for both
                if len(hist_a) < window or len(hist_b) < window:
                    continue

                # align by most recent frames: take last `window` entries
                seq_a = hist_a[-window:]
                seq_b = hist_b[-window:]

                # compute relative vectors b->a for each aligned time step
                rel_dists = []
                projections = []
                for k in range(window):
                    pa = seq_a[k]['pos']
                    pb = seq_b[k]['pos']
                    rel = pa - pb
                    dist = np.linalg.norm(rel)
                    rel_dists.append(dist)

                    # estimate motion direction of b at this window (use next/prev if available)
                    if k > 0:
                        prev_pb = seq_b[k-1]['pos']
                    else:
                        prev_pb = seq_b[k]['pos']
                    motion = pb - prev_pb
                    if np.linalg.norm(motion) > 1e-3:
                        # projection of relative vector onto negative motion (behind)
                        dir_norm = motion / (np.linalg.norm(motion) + 1e-6)
                        proj = np.dot(rel, -dir_norm)
                        projections.append(proj)

                if len(rel_dists) < window:
                    continue

                mean_dist = float(np.mean(rel_dists))
                std_dist = float(np.std(rel_dists))

                # require mean distance within stalking range and low variance (consistent following)
                if mean_dist >= min_dist and mean_dist <= max_dist and std_dist < (0.25 * mean_dist):
                    # check projection consistency: most projections should be positive (i.e., a is behind b)
                    if projections:
                        pos_count = sum(1 for p in projections if p > 0)
                        if pos_count / float(len(projections)) > 0.75:
                            return True

        return False

    def _detect_decoy_pattern(self, tracks_dict: Dict[int, Dict]) -> bool:
        """Detect a decoy pattern: one loiterer while another approaches a nearby target quickly.

        Heuristic:
          - Identify candidates that have low movement (loiterers) over a short window.
          - Identify other tracks that show a recent velocity increase and whose distance
            to the loiterer decreases rapidly.
        """
        if len(tracks_dict) < 2:
            return False

        window = 10
        min_approach_speed = float(self.cfg.get('decoy_min_approach_speed_px', 5.0))
        close_dist = float(self.cfg.get('decoy_close_distance_px', 60.0))

        for tid_loiter, data_loiter in tracks_dict.items():
            hist_loiter = list(self.position_history.get(tid_loiter, []))
            if len(hist_loiter) < window:
                continue

            # compute loiter displacement
            pos_seq = np.array([e['pos'] for e in hist_loiter[-window:]])
            disp = np.linalg.norm(pos_seq[-1] - pos_seq[0])
            if disp > 30:  # not loitering if moved a lot
                continue

            # check other tracks for approach
            for tid_other, data_other in tracks_dict.items():
                if tid_other == tid_loiter:
                    continue
                hist_other = list(self.position_history.get(tid_other, []))
                if len(hist_other) < window:
                    continue

                # recent speed change
                speeds = [e['v'] for e in self.velocity_history.get(tid_other, [])][-window:]
                if len(speeds) < 3:
                    continue
                if np.median(speeds[:-1]) < 1e-3:
                    speed_ratio = speeds[-1] / (np.median(speeds[:-1]) + 1e-6)
                else:
                    speed_ratio = speeds[-1] / (np.median(speeds[:-1]) + 1e-6)

                if speeds[-1] < min_approach_speed and speed_ratio < 1.5:
                    continue

                # check distance decrease to loiterer
                pos_loiter = hist_loiter[-window:]
                pos_other = hist_other[-window:]
                # compare last and earlier distances
                earlier_dist = np.linalg.norm(pos_other[0]['pos'] - pos_loiter[0]['pos'])
                later_dist = np.linalg.norm(pos_other[-1]['pos'] - pos_loiter[-1]['pos'])
                if earlier_dist - later_dist > 40 and later_dist < close_dist:
                    return True

        return False

    def _detect_normal_gait(self, metrics: Dict[str, float], seq: List[Dict[str, Any]]) -> float:
        """Compute a normality score [0..1] for a gait sequence.

        Criteria (weighted):
          - stride consistency and sufficient stride length
          - coordinated arm swing
          - upright posture (low crouch_score, low aggressive stance)
          - predictable trajectory (low path_deviation and low hesitation)
        """
        try:
            # default weights
            w_stride = 0.35
            w_arm = 0.25
            w_posture = 0.20
            w_trajectory = 0.20

            # --- stride metrics ---
            ankle_positions_l = []
            ankle_positions_r = []
            for entry in seq:
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    ankle_positions_l.append(np.array(k[15][:2], dtype=float))
                    ankle_positions_r.append(np.array(k[16][:2], dtype=float))
                except Exception:
                    continue

            stride_mean = 0.0
            stride_var_norm = 1.0
            if len(ankle_positions_l) > 3 and len(ankle_positions_r) > 3:
                l_moves = [np.linalg.norm(ankle_positions_l[i] - ankle_positions_l[i-1]) for i in range(1, len(ankle_positions_l))]
                r_moves = [np.linalg.norm(ankle_positions_r[i] - ankle_positions_r[i-1]) for i in range(1, len(ankle_positions_r))]
                avg_stride = float((np.mean(l_moves) + np.mean(r_moves)) / 2.0)
                stride_std = float(np.std(l_moves + r_moves)) if (l_moves + r_moves) else 0.0
                stride_mean = avg_stride
                stride_var_norm = stride_std / max(1e-3, avg_stride)

            # expected stride (roughly proportional to height)
            if len(person_heights := [h for h in getattr(self, '_last_person_heights', [])]) > 0:
                mean_height = np.mean(person_heights)
            else:
                mean_height = 80.0
            expected_stride = max(1.0, mean_height * 0.15)

            # stride_score: 1.0 when stride close to expected and low variance
            stride_len_score = min(1.0, stride_mean / expected_stride) if expected_stride > 0 else 0.0
            stride_consistency = max(0.0, 1.0 - min(1.0, stride_var_norm))
            stride_score = 0.6 * stride_len_score + 0.4 * stride_consistency

            # --- arm swing --- compute average wrist-shoulder distance
            swings = []
            for entry in seq:
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    left_wrist = np.array(k[9][:2], dtype=float)
                    left_sh = np.array(k[5][:2], dtype=float)
                    right_wrist = np.array(k[10][:2], dtype=float)
                    right_sh = np.array(k[6][:2], dtype=float)
                    swings.append(np.linalg.norm(left_wrist - left_sh))
                    swings.append(np.linalg.norm(right_wrist - right_sh))
                except Exception:
                    continue
            avg_swing = float(np.mean(swings)) if swings else 0.0
            expected_swing = max(1.0, expected_stride * 0.4)
            arm_score = min(1.0, avg_swing / expected_swing)

            # --- posture --- use crouch_score and average aggressive stance score
            crouch_score = float(metrics.get('crouch_score', 0.0))
            # aggressive average across sequence
            aggr_scores = []
            for entry in seq:
                k = entry.get('keypoints')
                if k is None:
                    continue
                try:
                    aggr_scores.append(self._detect_aggressive_stance(np.array(k)))
                except Exception:
                    continue
            aggr_avg = float(np.mean(aggr_scores)) if aggr_scores else 0.0
            posture_score = (1.0 - crouch_score) * 0.7 + (1.0 - aggr_avg) * 0.3

            # --- trajectory --- rely on existing metrics
            path_dev = float(metrics.get('path_deviation', 0.0))
            hesitation = float(metrics.get('hesitation_score', 0.0))
            traj_score = max(0.0, 1.0 - min(1.0, path_dev / 0.2)) * (1.0 - hesitation)

            # combine
            normality = float(
                w_stride * stride_score
                + w_arm * arm_score
                + w_posture * posture_score
                + w_trajectory * traj_score
            )

            return max(0.0, min(1.0, normality))
        except Exception:
            return 0.0

    def _compute_suspicious_score(self, metrics: Dict[str, float], behaviors: List[str]) -> float:
        """Combine suspicious metrics into a single score [0..1].

        Weights are tuned to prefer strong indicators like stop-start and camera avoidance,
        while still including path deviation, hesitation, and leg spread.
        """
        try:
            w_stop = 0.3
            w_path = 0.25
            w_leg = 0.2
            w_hes = 0.15
            w_cam = 0.1

            stop = float(metrics.get('stop_start_score', 0.0))
            path = float(metrics.get('path_deviation', 0.0))
            leg = float(metrics.get('leg_spread', 0.0))
            hes = float(metrics.get('hesitation_score', 0.0))
            cam = float(metrics.get('camera_avoidance_score', 0.0))

            score = w_stop * stop + w_path * path + w_leg * leg + w_hes * hes + w_cam * cam

            # boost if specific suspicious behaviors are present
            if 'erratic_path' in behaviors or 'camera_avoidance' in behaviors:
                score = min(1.0, score + 0.1)
            if 'stop_start' in behaviors and 'erratic_path' in behaviors:
                score = min(1.0, score + 0.15)

            return max(0.0, min(1.0, float(score)))
        except Exception:
            return 0.0