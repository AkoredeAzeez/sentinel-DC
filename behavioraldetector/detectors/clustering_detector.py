import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from .timer import Timer


class ClusteringDetector(BaseDetector):
    def __init__(self, config: Dict, timer: Timer, frame_width: int = 640, frame_height: int = 480):
        super().__init__(config, timer)
        
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Clustering config
        clustering_config = self.config.get('clustering', {})
        
        # Core parameters
        self.min_cluster_size = clustering_config.get('min_cluster_size', 3)
        self.velocity_window = clustering_config.get('velocity_window', 10)  # frames for velocity calc
        self.static_velocity_threshold = clustering_config.get('static_velocity_threshold', 20)  # px/frame
        self.confidence_threshold = clustering_config.get('confidence_threshold', 0.3)
        self.side_overlap_threshold = clustering_config.get('side_overlap_threshold', 0.2)  # 20% of height
        
        # Reference dimensions for pose-based calibration (in pixels)
        self.reference_shoulder_width = clustering_config.get('reference_shoulder_width', 60)
        self.reference_bbox_height = clustering_config.get('reference_bbox_height', 120)
        
        # Pose keypoint pairs for distance calculation
        self.shoulder_indices = (5, 6)  # Left shoulder, right shoulder (COCO format)
        self.hip_indices = (11, 12)     # Left hip, right hip
        
        # Track state
        self.track_histories = defaultdict(lambda: deque(maxlen=self.velocity_window))
        
        # Persistent cluster tracking
        self.active_clusters = {}  # cluster_id -> {core_track_id, track_ids, center, radius, ...}
        self.next_cluster_id = 0
        self.cluster_grace_frames = clustering_config.get('cluster_grace_frames', 15)  # Frames to keep cluster alive
        
        print(f"ClusteringDetector initialized (min_cluster_size={self.min_cluster_size}, static_threshold={self.static_velocity_threshold}px/frame)")
        
        # Debug overlay
        def debug_overlay(frame):
            try:
                import cv2
                for cluster_id, cluster_info in self.active_clusters.items():
                    center = cluster_info.get('center')
                    radius = cluster_info.get('radius')
                    size = len(cluster_info.get('track_ids', []))
                    
                    if center and radius:
                        color = (0, 255, 255)  # Cyan
                        cv2.circle(frame, center, radius, color, 3)
                        cv2.putText(frame, f"Cluster {cluster_id}:{size}", 
                                  (center[0] - radius//2, center[1] - radius - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            except Exception:
                pass
        
        self.debug_overlay = debug_overlay
    
    def _extract_pose_distance(self, keypoints: List, idx1: int, idx2: int) -> Optional[float]:
        """Extract distance between two keypoints if both are valid"""
        if not keypoints or len(keypoints) <= max(idx1, idx2):
            return None
        
        kp1, kp2 = keypoints[idx1], keypoints[idx2]
        if kp1 is None or kp2 is None:
            return None
        
        # Keypoints format: (x, y) or (x, y, confidence)
        if len(kp1) < 2 or len(kp2) < 2:
            return None
        
        # Check confidence if available
        if len(kp1) > 2 and kp1[2] < 0.3:
            return None
        if len(kp2) > 2 and kp2[2] < 0.3:
            return None
        
        return np.sqrt((kp2[0] - kp1[0])**2 + (kp2[1] - kp1[1])**2)
    
    def _calibrate_clustering_distance(self, tracked_objects: List[TrackedObject]) -> float:
        """
        Calibrate the clustering distance threshold based on bbox sizes and pose data.
        Returns the minimum distance (in pixels) that defines clustering proximity.
        """
        bbox_widths = []
        bbox_heights = []
        shoulder_widths = []
        
        for obj in tracked_objects:
            # Extract bbox dimensions
            tlbr = obj.get('tlbr')
            if tlbr:
                width = tlbr[2] - tlbr[0]
                height = tlbr[3] - tlbr[1]
                bbox_widths.append(width)
                bbox_heights.append(height)
            
            # Extract pose-based measurements
            keypoints = obj.get('keypoints')
            if keypoints:
                shoulder_dist = self._extract_pose_distance(keypoints, *self.shoulder_indices)
                if shoulder_dist:
                    shoulder_widths.append(shoulder_dist)
        
        # Default fallback
        default_distance = self.reference_bbox_height * 0.5
        
        if not bbox_widths and not shoulder_widths:
            return default_distance
        
        # Calculate scale factor from bbox data
        if bbox_heights:
            avg_height = np.mean(bbox_heights)
            scale_factor = avg_height / self.reference_bbox_height
        else:
            scale_factor = 1.0
        
        # Refine with pose data if available
        if shoulder_widths:
            avg_shoulder = np.mean(shoulder_widths)
            pose_scale = avg_shoulder / self.reference_shoulder_width
            # Average bbox and pose scaling
            scale_factor = (scale_factor + pose_scale) / 2.0
        
        # Calculate average bbox width for proximity threshold
        if bbox_widths:
            avg_width = np.mean(bbox_widths)
            # Clustering distance = half of average bbox width (scaled)
            clustering_distance = avg_width * 0.5 * scale_factor
        else:
            clustering_distance = default_distance * scale_factor
        
        # Clamp to reasonable bounds
        return max(20, min(200, clustering_distance))
    
    def _check_side_overlap(self, tlbr1: Tuple, tlbr2: Tuple) -> bool:
        """
        Check if two bboxes have significant SIDE overlap (not top/bottom).
        Overlap must be at least 40% of the height to count.
        """
        x1_min, y1_min, x1_max, y1_max = tlbr1
        x2_min, y2_min, x2_max, y2_max = tlbr2
        
        # Check if there's horizontal overlap (side-by-side)
        x_overlap = not (x1_max < x2_min or x2_max < x1_min)
        if not x_overlap:
            return False
        
        # Calculate vertical overlap
        y_overlap_start = max(y1_min, y2_min)
        y_overlap_end = min(y1_max, y2_max)
        
        if y_overlap_end <= y_overlap_start:
            return False  # No vertical overlap
        
        overlap_height = y_overlap_end - y_overlap_start
        
        # Calculate heights
        height1 = y1_max - y1_min
        height2 = y2_max - y2_min
        
        # Check if overlap is at least 40% of BOTH heights
        overlap_ratio1 = overlap_height / height1 if height1 > 0 else 0
        overlap_ratio2 = overlap_height / height2 if height2 > 0 else 0
        
        # Both must have at least 40% overlap
        return (overlap_ratio1 >= self.side_overlap_threshold and 
                overlap_ratio2 >= self.side_overlap_threshold)
    
    def _calculate_velocity(self, track_id: int) -> Optional[float]:
        """Calculate average velocity magnitude for a track"""
        history = list(self.track_histories[track_id])
        if len(history) < 2:
            return None
        
        velocities = []
        for i in range(1, len(history)):
            dx = history[i][0] - history[i-1][0]
            dy = history[i][1] - history[i-1][1]
            dt = history[i][2] - history[i-1][2]
            
            if dt > 0:
                speed = np.sqrt(dx**2 + dy**2) / dt
                velocities.append(speed)
        
        return np.mean(velocities) if velocities else None
    
    def _check_all_static(self, track_ids: List[int]) -> bool:
        """Check if all tracks are almost static (stationary)"""
        velocities = []
        
        for tid in track_ids:
            vel = self._calculate_velocity(tid)
            if vel is not None:
                velocities.append(vel)
        
        # If no velocity data yet, allow cluster formation
        if not velocities:
            return True
        
        # All velocities must be below static threshold
        max_velocity = max(velocities)
        return max_velocity < self.static_velocity_threshold
    
    def _find_new_clusters(self, tracked_objects: List[TrackedObject], 
                          clustering_distance: float) -> List[List[int]]:
        """
        Find clusters using criteria:
        1. Side bbox overlap (40%+ height) or proximity within clustering_distance
        2. All members must be almost static (stationary)
        3. Minimum cluster size
        """
        if len(tracked_objects) < self.min_cluster_size:
            return []
        
        # Build adjacency based on spatial proximity
        track_ids = []
        positions = []
        bboxes = []
        
        for obj in tracked_objects:
            track_id = obj.get('track_id')
            tlbr = obj.get('tlbr')
            
            if track_id is None or tlbr is None:
                continue
            
            track_ids.append(track_id)
            cx, cy = self.center_from_tlbr(tlbr)
            positions.append((cx, cy))
            bboxes.append(tlbr)
        
        if len(track_ids) < self.min_cluster_size:
            return []
        
        n = len(track_ids)
        adjacency = np.zeros((n, n), dtype=bool)
        
        # Check pairwise proximity and side overlap
        for i in range(n):
            for j in range(i + 1, n):
                # Check significant side overlap (40%+ height)
                side_overlap = self._check_side_overlap(bboxes[i], bboxes[j])
                
                # Check center distance
                dist = np.sqrt((positions[i][0] - positions[j][0])**2 + 
                             (positions[i][1] - positions[j][1])**2)
                proximity = dist <= clustering_distance
                
                # Connect if side overlap OR proximity
                if side_overlap or proximity:
                    adjacency[i, j] = True
                    adjacency[j, i] = True
        
        # Find connected components (clusters)
        visited = [False] * n
        clusters = []
        
        def dfs(node, cluster):
            visited[node] = True
            cluster.append(track_ids[node])
            for neighbor in range(n):
                if adjacency[node, neighbor] and not visited[neighbor]:
                    dfs(neighbor, cluster)
        
        for i in range(n):
            if not visited[i]:
                cluster = []
                dfs(i, cluster)
                
                # Verify cluster meets all criteria
                if len(cluster) >= self.min_cluster_size:
                    # Check that ALL members are almost static
                    if self._check_all_static(cluster):
                        clusters.append(cluster)
        
        return clusters
    
    def _find_core_track(self, cluster_tracks: List[int], positions: Dict[int, Tuple[int, int]]) -> int:
        """Find the track closest to the cluster center (the core person)"""
        # Get positions of all tracks in cluster
        cluster_positions = [positions[tid] for tid in cluster_tracks if tid in positions]
        
        if not cluster_positions:
            return cluster_tracks[0]
        
        # Calculate cluster center
        center = np.mean(cluster_positions, axis=0)
        
        # Find closest track to center
        min_dist = float('inf')
        core_track = cluster_tracks[0]
        
        for tid in cluster_tracks:
            if tid in positions:
                pos = positions[tid]
                dist = np.sqrt((pos[0] - center[0])**2 + (pos[1] - center[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    core_track = tid
        
        return core_track
    
    def _update_cluster_position(self, cluster_info: Dict, positions: Dict[int, Tuple[int, int]]):
        """Update cluster circle position based on core track"""
        track_ids = cluster_info['track_ids']
        
        # Get all cluster member positions that are currently visible
        cluster_positions = [positions[tid] for tid in track_ids if tid in positions]
        
        if not cluster_positions:
            return
        
        core_track = cluster_info.get('core_track_id')
        
        # If core track is still present, follow it
        if core_track in positions:
            core_pos = positions[core_track]
        else:
            # Core disappeared, find new core from active members
            active_tracks = [tid for tid in track_ids if tid in positions]
            if not active_tracks:
                return
            core_track = self._find_core_track(active_tracks, positions)
            cluster_info['core_track_id'] = core_track
            core_pos = positions[core_track]
        
        # Calculate radius (max distance from core + padding)
        core_array = np.array([core_pos])
        positions_array = np.array(cluster_positions)
        distances = np.linalg.norm(positions_array - core_array, axis=1)
        radius = int(np.max(distances) + 40)  # More padding for stability
        
        # Smooth radius changes (prevent jittery circles)
        old_radius = cluster_info.get('radius', radius)
        if old_radius:
            # Exponential smoothing: 70% old, 30% new
            radius = int(old_radius * 0.7 + radius * 0.3)
        
        # Update cluster info
        cluster_info['center'] = (int(core_pos[0]), int(core_pos[1]))
        cluster_info['radius'] = radius
    
    def _match_cluster_to_existing(self, new_cluster: List[int]) -> Optional[int]:
        """Check if new cluster matches an existing active cluster"""
        new_set = set(new_cluster)
        
        best_match = None
        best_overlap = 0
        
        for cluster_id, cluster_info in self.active_clusters.items():
            existing_set = set(cluster_info['track_ids'])
            
            # Calculate overlap (Jaccard similarity)
            intersection = len(new_set & existing_set)
            union = len(new_set | existing_set)
            
            if union > 0:
                overlap_ratio = intersection / union
                
                # Also check simple intersection ratio (more lenient)
                intersection_ratio = intersection / min(len(new_set), len(existing_set))
                
                # Use the better of the two metrics
                effective_overlap = max(overlap_ratio, intersection_ratio * 0.7)
                
                # Track best match
                if effective_overlap > best_overlap:
                    best_overlap = effective_overlap
                    best_match = cluster_id
        
        # If at least 40% overlap, consider it the same cluster
        if best_overlap >= 0.4:
            return best_match
        
        return None
    
    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        """Main analysis method with persistent cluster tracking"""
        # Filter to only analyze humans (class 0)
        human_objects = [obj for obj in tracked_objects if obj.get('cls', 0) == 0]
        
        # Update track histories
        timestamp = self.timer.time()
        positions = {}
        
        for obj in human_objects:
            track_id = obj.get('track_id')
            tlbr = obj.get('tlbr')
            
            if track_id is not None and tlbr is not None:
                cx, cy = self.center_from_tlbr(tlbr)
                self.track_histories[track_id].append((cx, cy, timestamp))
                positions[track_id] = (cx, cy)
        
        # Calibrate clustering distance based on current detections
        clustering_distance = self._calibrate_clustering_distance(human_objects)
        
        # Find new clusters in current frame
        new_clusters = self._find_new_clusters(human_objects, clustering_distance)
        
        # Match new clusters to existing active clusters
        matched_cluster_ids = set()
        
        for new_cluster in new_clusters:
            cluster_id = self._match_cluster_to_existing(new_cluster)
            
            if cluster_id is not None:
                # Update existing cluster
                self.active_clusters[cluster_id]['track_ids'] = new_cluster
                self.active_clusters[cluster_id]['last_seen'] = self.timer.frame
                self._update_cluster_position(self.active_clusters[cluster_id], positions)
                matched_cluster_ids.add(cluster_id)
            else:
                # Create new cluster
                cluster_id = self.next_cluster_id
                self.next_cluster_id += 1
                
                core_track = self._find_core_track(new_cluster, positions)
                
                self.active_clusters[cluster_id] = {
                    'cluster_id': cluster_id,
                    'core_track_id': core_track,
                    'track_ids': new_cluster,
                    'first_seen': self.timer.frame,
                    'last_seen': self.timer.frame,
                    'center': None,
                    'radius': None
                }
                
                self._update_cluster_position(self.active_clusters[cluster_id], positions)
                matched_cluster_ids.add(cluster_id)
        
        # Remove clusters that dropped below minimum size or are too old
        clusters_to_remove = []
        current_frame = self.timer.frame
        
        for cluster_id, cluster_info in self.active_clusters.items():
            if cluster_id not in matched_cluster_ids:
                # Check how many members are still present
                active_members = [tid for tid in cluster_info['track_ids'] if tid in positions]
                
                # Grace period: keep cluster alive for a few frames even if criteria not met
                frames_since_update = current_frame - cluster_info.get('last_seen', current_frame)
                
                if len(active_members) < self.min_cluster_size:
                    # Only remove if grace period expired
                    if frames_since_update > self.cluster_grace_frames:
                        clusters_to_remove.append(cluster_id)
                    else:
                        # Keep alive with remaining members, update position
                        if active_members:
                            cluster_info['track_ids'] = active_members
                            self._update_cluster_position(cluster_info, positions)
                else:
                    # Enough members still present, update normally
                    cluster_info['track_ids'] = active_members
                    cluster_info['last_seen'] = current_frame
                    self._update_cluster_position(cluster_info, positions)
        
        for cluster_id in clusters_to_remove:
            del self.active_clusters[cluster_id]
        
        # Create detection events for active clusters
        detections = []
        
        for cluster_id, cluster_info in self.active_clusters.items():
            cluster_tracks = cluster_info['track_ids']
            
            # Calculate confidence
            velocities = [self._calculate_velocity(tid) for tid in cluster_tracks]
            velocities = [v for v in velocities if v is not None]
            
            if velocities:
                avg_velocity = np.mean(velocities)
                vel_std = np.std(velocities)
                vel_confidence = 1.0 - min(1.0, vel_std / (avg_velocity + 1.0))
            else:
                vel_confidence = 0.7
            
            size_confidence = min(1.0, len(cluster_tracks) / 10.0)
            confidence = (vel_confidence * 0.6 + size_confidence * 0.4)
            
            if confidence < self.confidence_threshold:
                continue
            
            # All clusters are stationary by definition
            pattern_type = f"stationary_cluster_{len(cluster_tracks)}"
            
            # Create detection event
            description = f"{pattern_type} detected (confidence: {confidence:.2f})"
            
            detection = DetectionEvent(
                event_type=EventType.CLUSTERING.value,
                confidence=confidence,
                track_ids=cluster_tracks,
                description=description,
                timestamp=timestamp,
                metadata={
                    'cluster_id': cluster_id,
                    'pattern_type': pattern_type,
                    'cluster_size': len(cluster_tracks),
                    'core_track_id': cluster_info['core_track_id'],
                    'clustering_distance_used': clustering_distance,
                    'frame_count': self.timer.frame,
                    'duration_frames': self.timer.frame - cluster_info['first_seen']
                }
            )
            
            detections.append(detection)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current detector status"""
        return {
            'detector_type': 'proximity_clustering',
            'active_tracks': len(self.track_histories),
            'active_clusters': len(self.active_clusters),
            'min_cluster_size': self.min_cluster_size,
            'static_velocity_threshold': self.static_velocity_threshold,
            'confidence_threshold': self.confidence_threshold,
            'side_overlap_threshold': self.side_overlap_threshold,
            'frame_count': self.timer.frame
        }
    
    def reset(self):
        """Reset detector state"""
        self.track_histories.clear()
        self.active_clusters.clear()
        self.next_cluster_id = 0