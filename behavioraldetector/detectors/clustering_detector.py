"""
Clustering Detection Module
Handles detection of people clustering or gathering in groups
Compatible with BaseDetector architecture
"""

import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Tuple

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from .timer import Timer

class ClusteringDetector(BaseDetector):
    """Detects when people form clusters or gather in groups"""

    def __init__(self, config: Dict, timer: Timer, frame_width: int = 640, frame_height: int = 480):
        """
        Initialize ClusteringDetector
        
        Args:
            config: Configuration dictionary with clustering parameters
            timer: Timer object for time calculations
            frame_width: Width of the video frame
            frame_height: Height of the video frame
        """
        super().__init__(config, timer)
        
        # Frame dimensions for density calculations
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_area = frame_width * frame_height
        
        # Get clustering-specific config
        clustering_config = self.config.get('clustering', {})
        
        # Clustering parameters
        self.group_size = clustering_config.get('group_size', 3)
        self.radius_px = clustering_config.get('radius_px', 100)
        self.duration_sec = clustering_config.get('duration_sec', 3.0)
        self.time_threshold = clustering_config.get('time_threshold', 120.0)
        self.max_history_length = clustering_config.get('max_history_length', 30)
        
        # Frame-based density detection parameters
        self.frame_density_threshold = clustering_config.get('frame_density_threshold', 5)  # people count for frame density
        self.frame_density_area_ratio = clustering_config.get('frame_density_area_ratio', 0.3)  # 30% of frame area
        self.high_density_confidence_bonus = clustering_config.get('high_density_confidence_bonus', 0.2)
        
        # Dynamic radius based on frame size (smaller frames = smaller radius)
        frame_diagonal = np.sqrt(frame_width**2 + frame_height**2)
        self.adaptive_radius = min(self.radius_px, frame_diagonal * 0.15)  # 15% of diagonal
        
        # Tracking state - using deque for position history
        self.position_history = defaultdict(lambda: deque(maxlen=self.max_history_length))
        self.clustering_state = {}  # {cluster_key: first_detection_time}
        self.cluster_history = defaultdict(list)  # {cluster_key: [timestamps]}
        
        # Convert duration to frames for consistency
        self.duration_frames = self.timer.seconds_to_frames(self.duration_sec)
        
        print(f"ClusteringDetector initialized: {frame_width}x{frame_height}, adaptive_radius={self.adaptive_radius:.1f}px")

        # Provide a debug overlay function for visualization in main loop
        # Keep recent detection messages (description, timestamp)
        self.last_detection_messages = deque(maxlen=10)

        def debug_overlay(frame):
            try:
                import cv2
                # Draw textual clustering alerts from recent detections
                y = 100
                for desc, ts in list(self.last_detection_messages):
                    # Only show messages up to 10 seconds old
                    if self.timer.time() - ts > 10.0:
                        continue
                    # Truncate long descriptions
                    display_msg = desc if len(desc) <= 80 else desc[:77] + '...'
                    cv2.putText(frame, display_msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)
                    y += 28
            except Exception:
                # Never crash the main loop due to overlay issues
                pass

        self.debug_overlay = debug_overlay
    
    def _extract_positions(self, tracked_objects: List[TrackedObject]) -> Dict[int, Tuple[int, int, float]]:
        """
        Extract positions from tracked objects
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            Dictionary of {track_id: (x, y, timestamp)}
        """
        positions = {}
        current_time = self.timer.time()
        
        for obj in tracked_objects:
            track_id = obj.get('track_id')
            if track_id is None:
                continue
                
            # Extract bounding box
            tlbr = obj.get('tlbr')
            if tlbr is None:
                continue
                
            # Get center point
            cx, cy = self.center_from_tlbr(tlbr)
            positions[track_id] = (cx, cy, current_time)
            
        return positions
    
    def _update_position_history(self, current_positions: Dict[int, Tuple[int, int, float]]):
        """Update position history for all tracks"""
        for track_id, (x, y, timestamp) in current_positions.items():
            self.position_history[track_id].append((x, y, timestamp))
    
    def _find_clusters(self, current_positions: Dict[int, Tuple[int, int, float]]) -> List[List[int]]:
        """
        Find clusters of people based on proximity and frame density
        
        Args:
            current_positions: Dictionary of current positions
            
        Returns:
            List of clusters, where each cluster is a list of track_ids
        """
        if len(current_positions) < self.group_size:
            return []
        
        # Convert to arrays for efficient computation
        track_ids = list(current_positions.keys())
        positions = np.array([(x, y) for x, y, _ in current_positions.values()])
        
        clusters = []
        used_ids = set()
        
        # First check for frame-based density clustering
        frame_density_cluster = self._check_frame_density_clustering(current_positions)
        if frame_density_cluster:
            clusters.append(frame_density_cluster)
            used_ids.update(frame_density_cluster)
        
        # Then find proximity-based clusters for remaining people
        for i, track_id in enumerate(track_ids):
            if track_id in used_ids:
                continue
                
            # Use adaptive radius for smaller frames
            radius_to_use = self.adaptive_radius
            
            # Calculate distances from current point to all others
            distances = np.linalg.norm(positions - positions[i], axis=1)
            close_indices = np.where(distances <= radius_to_use)[0]
            
            # Get track IDs that aren't already used
            cluster_candidates = [track_ids[j] for j in close_indices if track_ids[j] not in used_ids]
            
            if len(cluster_candidates) >= self.group_size:
                clusters.append(cluster_candidates)
                used_ids.update(cluster_candidates)
        
        return clusters
    
    def _check_frame_density_clustering(self, current_positions: Dict[int, Tuple[int, int, float]]) -> List[int]:
        """
        Check if there's high density clustering across the entire frame
        
        Args:
            current_positions: Dictionary of current positions
            
        Returns:
            List of track_ids if frame density clustering detected, empty list otherwise
        """
        if len(current_positions) < self.frame_density_threshold:
            return []
        
        # Calculate the convex hull area of all people
        positions = np.array([(x, y) for x, y, _ in current_positions.values()])
        
        if len(positions) < 3:  # Need at least 3 points for area calculation
            return []
        
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(positions)
            occupied_area = hull.volume  # In 2D, volume is area
        except (ImportError, Exception):
            # Fallback: use bounding box area
            min_x, min_y = np.min(positions, axis=0)
            max_x, max_y = np.max(positions, axis=0)
            occupied_area = max(1, (max_x - min_x) * (max_y - min_y))  # Avoid division by zero
        
        # Check if the occupied area is small relative to frame size
        area_ratio = occupied_area / self.frame_area
        density_per_area = len(current_positions) / occupied_area if occupied_area > 0 else float('inf')
        
        # High density conditions:
        # 1. Many people in small area (< 30% of frame)
        # 2. OR very high people density per pixel
        if (area_ratio < self.frame_density_area_ratio and len(current_positions) >= self.frame_density_threshold) or \
           (density_per_area > 0.0001):  # Adjust threshold as needed
            
            print(f"Frame density clustering detected: {len(current_positions)} people in {area_ratio:.2%} of frame")
            return list(current_positions.keys())
        
        return []
    
    def _calculate_cluster_metrics(self, cluster: List[int], current_positions: Dict[int, Tuple[int, int, float]]) -> Dict:
        """
        Calculate various metrics for a cluster
        
        Args:
            cluster: List of track_ids in the cluster
            current_positions: Current position data
            
        Returns:
            Dictionary of cluster metrics
        """
        if not cluster:
            return {}
        
        # Get positions for cluster members
        cluster_positions = []
        for track_id in cluster:
            if track_id in current_positions:
                x, y, _ = current_positions[track_id]
                cluster_positions.append((x, y))
        
        if not cluster_positions:
            return {}
        
        positions_array = np.array(cluster_positions)
        
        # Calculate cluster center
        center = np.mean(positions_array, axis=0)
        
        # Calculate cluster spread
        distances_from_center = np.linalg.norm(positions_array - center, axis=1)
        max_spread = np.max(distances_from_center)
        avg_spread = np.mean(distances_from_center)
        
        # Calculate cluster density
        area = np.pi * (max_spread ** 2) if max_spread > 0 else 1.0
        density = len(cluster) / area
        
        return {
            'center': tuple(center.astype(int)),
            'max_spread': float(max_spread),
            'avg_spread': float(avg_spread),
            'density': float(density),
            'size': len(cluster)
        }
    
    def _analyze_cluster_stability(self, cluster_key: Tuple[int, ...], timestamp: float) -> float:
        """
        Analyze how stable a cluster has been over time
        
        Args:
            cluster_key: Tuple of sorted track_ids representing the cluster
            timestamp: Current timestamp
            
        Returns:
            Stability score (0.0 to 1.0)
        """
        if cluster_key not in self.cluster_history:
            return 0.0
        
        history = self.cluster_history[cluster_key]
        if not history:
            return 0.0
        
        # Calculate time since first detection
        first_seen = history[0]
        duration = timestamp - first_seen
        
        # Calculate duration score
        duration_score = min(1.0, duration / self.duration_sec)
        
        # Check for consistency (recent detections)
        recent_window = 10.0  # seconds
        recent_detections = sum(1 for t in history if timestamp - t < recent_window)
        consistency_score = min(1.0, recent_detections / 5.0)
        
        return (duration_score * 0.7 + consistency_score * 0.3)
    
    def _detect_clustering_patterns(self, clusters: List[List[int]], current_positions: Dict[int, Tuple[int, int, float]]) -> List[str]:
        """
        Detect specific clustering patterns including frame density analysis
        
        Args:
            clusters: List of current clusters
            current_positions: Current position data
            
        Returns:
            List of detected pattern descriptions
        """
        patterns = []
        total_people = len(current_positions)
        
        for cluster in clusters:
            if len(cluster) < self.group_size:
                continue
                
            metrics = self._calculate_cluster_metrics(cluster, current_positions)
            if not metrics:
                continue
            
            cluster_size = len(cluster)
            
            # Frame density patterns
            frame_occupancy = total_people / (self.frame_area / 10000)  # People per 100x100 px area
            if frame_occupancy > 0.5:  # High frame density
                patterns.append(f"High frame density ({total_people} people in frame)")
            
            # Large crowd pattern - lower threshold for small frames
            crowd_threshold = max(5, int(self.frame_area / 50000))  # Adaptive based on frame size
            if cluster_size >= crowd_threshold:
                patterns.append(f"Crowd formation ({cluster_size} people)")
            
            # Dense clustering pattern - adjusted for frame size
            if metrics['density'] > 0.02:
                patterns.append(f"Dense cluster of {cluster_size} people")
            
            # Frame-relative clustering
            cluster_area_ratio = (np.pi * (metrics['max_spread'] ** 2)) / self.frame_area
            if cluster_area_ratio > 0.1 and cluster_size >= 4:  # Cluster occupies >10% of frame
                patterns.append(f"Large area cluster (covers {cluster_area_ratio:.1%} of frame)")
            
            # Tight formation pattern - adaptive threshold
            tight_threshold = min(50, self.frame_width * 0.08)  # 8% of frame width
            if metrics['max_spread'] < tight_threshold:
                patterns.append(f"Tight formation ({metrics['max_spread']:.1f}px spread)")
            
            # Dispersed but connected pattern
            dispersed_threshold = max(150, self.frame_width * 0.25)  # 25% of frame width
            if metrics['max_spread'] > dispersed_threshold and cluster_size >= 4:
                patterns.append(f"Dispersed group ({cluster_size} people over {metrics['max_spread']:.1f}px)")
            
            # Special case: Most people in frame are in this cluster
            if cluster_size >= total_people * 0.8 and total_people >= 3:
                patterns.append(f"Major clustering ({cluster_size}/{total_people} people grouped)")
        
        return patterns
    
    def _cleanup_old_states(self, current_clusters: List[List[int]], timestamp: float):
        """
        Clean up old clustering states that are no longer active
        
        Args:
            current_clusters: List of current active clusters
            timestamp: Current timestamp
        """
        # Convert current clusters to keys
        current_keys = set()
        for cluster in current_clusters:
            key = tuple(sorted(cluster))
            current_keys.add(key)
        
        # Remove old clustering states
        old_keys = list(self.clustering_state.keys())
        for key in old_keys:
            if key not in current_keys:
                if timestamp - self.clustering_state[key] > self.time_threshold:
                    del self.clustering_state[key]
        
        # Clean up history
        cutoff_time = timestamp - self.time_threshold
        for key in list(self.cluster_history.keys()):
            # Remove old entries
            self.cluster_history[key] = [
                t for t in self.cluster_history[key] if t > cutoff_time
            ]
            # Remove empty histories
            if not self.cluster_history[key] and key not in current_keys:
                del self.cluster_history[key]
        
        # Clean up position history for inactive tracks
        active_track_ids = set()
        for cluster in current_clusters:
            active_track_ids.update(cluster)
        
        inactive_threshold = 30.0  # seconds
        for track_id in list(self.position_history.keys()):
            if track_id not in active_track_ids:
                history = self.position_history[track_id]
                if history and timestamp - history[-1][2] > inactive_threshold:
                    del self.position_history[track_id]
    
    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        """
        Analyze tracked objects for clustering behaviors
        
        Args:
            tracked_objects: List of tracked object dictionaries
            
        Returns:
            List of DetectionEvent objects
        """
        
        # Extract current positions
        current_positions = self._extract_positions(tracked_objects)
        
        # Update position history
        self._update_position_history(current_positions)
        
        # Find current clusters
        clusters = self._find_clusters(current_positions)
        
        detections = []
        timestamp = self.timer.time()
        
        if not clusters:
            self._cleanup_old_states([], timestamp)
            return detections
        
        # Process each cluster
        for cluster in clusters:
            if len(cluster) < self.group_size:
                continue
            
            cluster_key = tuple(sorted(cluster))
            
            # Track cluster state
            if cluster_key not in self.clustering_state:
                # New cluster detected
                self.clustering_state[cluster_key] = timestamp
                self.cluster_history[cluster_key] = [timestamp]
            else:
                # Update existing cluster
                self.cluster_history[cluster_key].append(timestamp)
                
                # Check if cluster has been stable long enough
                cluster_duration = timestamp - self.clustering_state[cluster_key]
                
                if cluster_duration >= self.duration_sec:
                    # Calculate metrics and patterns
                    metrics = self._calculate_cluster_metrics(cluster, current_positions)
                    stability = self._analyze_cluster_stability(cluster_key, timestamp)
                    patterns = self._detect_clustering_patterns([cluster], current_positions)
                    
                    # Calculate confidence with enhanced factors
                    base_confidence = 0.6
                    
                    # Size bonus - more people = higher confidence
                    size_bonus = min(0.25, (len(cluster) - self.group_size) * 0.04)
                    
                    # Stability bonus - longer duration = higher confidence
                    stability_bonus = stability * 0.15
                    
                    # Density bonus for tight formations
                    density_bonus = 0.0
                    if metrics and metrics['max_spread'] < self.adaptive_radius:
                        density_bonus = 0.1
                    
                    # Frame density bonus - many people in small frame
                    frame_density_bonus = 0.0
                    total_people = len(current_positions)
                    frame_density = total_people / (self.frame_area / 10000)  # People per 100x100 area
                    
                    if frame_density > 0.3:  # High frame density
                        frame_density_bonus = min(0.15, frame_density * 0.1)
                    
                    # Large cluster bonus - significant portion of people in frame
                    large_cluster_bonus = 0.0
                    if total_people >= 3 and len(cluster) >= total_people * 0.6:  # 60% of people
                        large_cluster_bonus = 0.1
                    
                    # Special high-confidence case: frame density clustering
                    if len(cluster) >= self.frame_density_threshold:
                        frame_density_bonus += self.high_density_confidence_bonus
                    
                    confidence = min(0.95, base_confidence + size_bonus + stability_bonus + 
                                   density_bonus + frame_density_bonus + large_cluster_bonus)
                    
                    # Create description
                    description_parts = [
                        f"Cluster of {len(cluster)} people detected for {cluster_duration:.1f}s"
                    ]
                    
                    if metrics:
                        description_parts.append(f"(spread: {metrics['max_spread']:.1f}px)")
                    
                    if patterns:
                        description_parts.extend(patterns[:2])  # Limit patterns for readability
                    
                    description = " - ".join(description_parts)
                    
                    # Create detection event
                    detection = DetectionEvent(
                        event_type=EventType.CLUSTERING.value,
                        confidence=confidence,
                        track_ids=cluster,
                        description=description,
                        timestamp=timestamp,
                        metadata={
                            'duration': cluster_duration,
                            'stability': stability,
                            'metrics': metrics,
                            'patterns': patterns,
                            'cluster_key': cluster_key,
                            'frame_count': self.timer.frame
                        }
                    )
                    
                    # Store recent detection message for debug overlay textual display
                    try:
                        self.last_detection_messages.append((description, timestamp))
                    except Exception:
                        pass

                    detections.append(detection)
        
        # Clean up old states
        self._cleanup_old_states(clusters, timestamp)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current clustering detector status"""
        timestamp = self.timer.time()
        
        active_clusters = []
        for key, start_time in self.clustering_state.items():
            duration = timestamp - start_time
            active_clusters.append({
                'cluster_id': key,
                'size': len(key),
                'duration': duration,
                'stable': duration >= self.duration_sec
            })
        
        return {
            'detector_type': 'clustering',
            'active_clusters': len(self.clustering_state),
            'cluster_details': active_clusters,
            'total_history_entries': sum(len(h) for h in self.cluster_history.values()),
            'tracked_objects': len(self.position_history),
            'frame_count': self.timer.frame,
            'parameters': {
                'group_size': self.group_size,
                'radius_px': self.radius_px,
                'duration_sec': self.duration_sec,
                'time_threshold': self.time_threshold
            }
        }
    
    def reset(self):
        """Reset all clustering state"""
        self.clustering_state.clear()
        self.cluster_history.clear()
        self.position_history.clear()