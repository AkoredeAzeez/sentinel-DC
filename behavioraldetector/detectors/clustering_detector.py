"""
Clustering Detection Module
Implements multiple clustering algorithms for behavior pattern detection
Based on UEBA clustering methodologies from literature
Compatible with BaseDetector architecture
"""

import numpy as np
import pandas as pd
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

from .base_detector import BaseDetector, DetectionEvent, EventType, TrackedObject
from .timer import Timer

class ClusteringDetector(BaseDetector):
    """Detects behavioral clustering patterns using multiple algorithms"""

    def __init__(self, config: Dict, timer: Timer, frame_width: int = 640, frame_height: int = 480):
        """
        Initialize ClusteringDetector with multiple algorithms

        Args:
            config: Configuration dictionary with clustering parameters
            timer: Timer object for time calculations
            frame_width: Width of the video frame
            frame_height: Height of the video frame
        """
        super().__init__(config, timer)

        # Frame dimensions
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Get clustering-specific config
        clustering_config = self.config

        # Algorithm selection and parameters
        self.algorithms = clustering_config.get('algorithms', ['kmeans', 'dbscan', 'gmm'])
        self.n_clusters_range = clustering_config.get('n_clusters_range', [2, 3, 4, 5])
        self.dbscan_eps = clustering_config.get('dbscan_eps', 0.5)
        self.dbscan_min_samples = clustering_config.get('dbscan_min_samples', 3)
        self.gmm_max_components = clustering_config.get('gmm_max_components', 5)

        # Behavioral feature extraction parameters
        self.feature_window = clustering_config.get('feature_window', 30)  # frames
        self.velocity_threshold = clustering_config.get('velocity_threshold', 50)  # px/frame
        self.direction_change_threshold = clustering_config.get('direction_change_threshold', 45)  # degrees
        
        # Depth-invariant features
        self.use_distance_invariant = clustering_config.get('use_distance_invariant', self.depth_enabled)

        # Detection thresholds
        self.min_cluster_size = clustering_config.get('min_cluster_size', 3)
        self.silhouette_threshold = clustering_config.get('silhouette_threshold', 0.3)
        self.confidence_threshold = clustering_config.get('confidence_threshold', 0.6)

        # State tracking
        self.track_histories = defaultdict(lambda: deque(maxlen=self.feature_window))
        self.cluster_cache = {}  # Cache recent clustering results
        self.anomaly_scores = defaultdict(float)

        # Scaler for feature normalization
        self.scaler = StandardScaler()

        # Current clusters for visualization
        self.current_clusters = []

        print(f"ClusteringDetector initialized with algorithms: {self.algorithms}")

        # Debug overlay
        self.last_detection_messages = deque(maxlen=10)
        self.active_clusters = []  # Store cluster info for drawing circles

        def debug_overlay(frame):
            try:
                import cv2
                for pattern in self.current_clusters:
                    center = pattern.get('center')
                    radius = pattern.get('radius')
                    if center and radius:
                        cv2.circle(frame, center, radius, (255, 0, 255), 3)  # Magenta circle
            except Exception:
                pass

        self.debug_overlay = debug_overlay
    
    def _extract_behavioral_features(self, tracked_objects: List[TrackedObject]) -> Tuple[np.ndarray, List[int]]:
        """
        Extract behavioral features from tracked objects for clustering

        Args:
            tracked_objects: List of tracked objects

        Returns:
            Tuple of (feature_matrix, track_ids)
        """
        features = []
        track_ids = []

        for obj in tracked_objects:
            track_id = obj.get('track_id')
            if track_id is None:
                continue

            # Update track history
            tlbr = obj.get('tlbr')
            if tlbr is None:
                continue

            cx, cy = self.center_from_tlbr(tlbr)
            timestamp = self.timer.time()
            self.track_histories[track_id].append((cx, cy, timestamp))

            # Need at least 2 points for velocity/direction
            if len(self.track_histories[track_id]) < 2:
                continue

            # Extract features based on mode
            if self.use_distance_invariant and self.distance_invariant_features:
                feature_vector = self._compute_distance_invariant_features(track_id, obj)
            else:
                feature_vector = self._compute_pixel_features(track_id)
                
            if feature_vector is not None:
                features.append(feature_vector)
                track_ids.append(track_id)

        if not features:
            return np.array([]), []

        return np.array(features), track_ids

    def _compute_pixel_features(self, track_id: int) -> Optional[np.ndarray]:
        """
        Compute pixel-based feature vector for a track (legacy method)

        Args:
            track_id: Track identifier

        Returns:
            Feature vector or None if insufficient data
        """
        history = list(self.track_histories[track_id])
        if len(history) < 3:
            return None

        # Position features
        positions = np.array([(x, y) for x, y, _ in history])
        center = np.mean(positions, axis=0)

        # Velocity features
        velocities = []
        for i in range(1, len(history)):
            dx = history[i][0] - history[i-1][0]
            dy = history[i][1] - history[i-1][1]
            dt = history[i][2] - history[i-1][2]
            if dt > 0:
                vx, vy = dx/dt, dy/dt
                speed = np.sqrt(vx**2 + vy**2)
                velocities.append((vx, vy, speed))

        if not velocities:
            return None

        vel_array = np.array(velocities)
        avg_velocity = np.mean(vel_array[:, :2], axis=0)
        avg_speed = np.mean(vel_array[:, 2])
        max_speed = np.max(vel_array[:, 2])
        speed_variance = np.var(vel_array[:, 2])

        # Direction change features
        directions = []
        for i in range(len(vel_array)):
            vx, vy = vel_array[i, :2]
            direction = np.arctan2(vy, vx) * 180 / np.pi
            directions.append(direction)

        direction_changes = []
        for i in range(1, len(directions)):
            change = abs(directions[i] - directions[i-1])
            direction_changes.append(min(change, 360 - change))

        avg_direction_change = np.mean(direction_changes) if direction_changes else 0
        max_direction_change = np.max(direction_changes) if direction_changes else 0

        # Spatial features
        spread_x = np.max(positions[:, 0]) - np.min(positions[:, 0])
        spread_y = np.max(positions[:, 1]) - np.min(positions[:, 1])
        area_covered = spread_x * spread_y

        # Combine features
        feature_vector = np.array([
            center[0], center[1],  # position
            avg_velocity[0], avg_velocity[1],  # velocity components
            avg_speed, max_speed, speed_variance,  # speed features
            avg_direction_change, max_direction_change,  # direction features
            spread_x, spread_y, area_covered  # spatial features
        ])

        return feature_vector
    
    def _compute_distance_invariant_features(self, track_id: int, tracked_object: TrackedObject) -> Optional[np.ndarray]:
        """
        Compute distance-invariant feature vector for a track

        Args:
            track_id: Track identifier
            tracked_object: Current tracked object with bbox and pose info

        Returns:
            Feature vector or None if insufficient data
        """
        if not self.distance_invariant_features:
            return None
            
        history = list(self.track_histories[track_id])
        if len(history) < 3:
            return None

        # Prepare bbox history (we need bbox for each position in history)
        # For now, use current bbox as approximation - in practice you'd store bbox history
        bbox_history = [tracked_object.get('tlbr', (0, 0, 10, 10))] * len(history)
        
        # Get pose keypoints if available (from pose detector integration)
        pose_history = None
        if hasattr(tracked_object, 'keypoints') and tracked_object.keypoints is not None:
            pose_history = [tracked_object.keypoints] * len(history)
        
        # Get object class for depth estimation
        obj_class = tracked_object.get('cls', 0)
        class_name = 'person' if obj_class == 0 else f'class_{obj_class}'
        
        # Extract distance-invariant features
        feature_vector = self.distance_invariant_features.extract_features(
            history, bbox_history, pose_history, class_name
        )
        
        return feature_vector
    
    def _apply_clustering_algorithms(self, features: np.ndarray) -> Dict[str, Dict]:
        """
        Apply multiple clustering algorithms to the feature data

        Args:
            features: Feature matrix

        Returns:
            Dictionary of algorithm results
        """
        if len(features) < 2:
            return {}

        # Normalize features
        features_scaled = self.scaler.fit_transform(features)

        results = {}

        # K-means clustering
        if 'kmeans' in self.algorithms:
            kmeans_results = self._apply_kmeans(features_scaled)
            if kmeans_results:
                results['kmeans'] = kmeans_results

        # DBSCAN clustering
        if 'dbscan' in self.algorithms:
            dbscan_results = self._apply_dbscan(features_scaled)
            if dbscan_results:
                results['dbscan'] = dbscan_results

        # Gaussian Mixture Model
        if 'gmm' in self.algorithms:
            gmm_results = self._apply_gmm(features_scaled)
            if gmm_results:
                results['gmm'] = gmm_results

        # Hierarchical clustering (BIRCH-like approach)
        if 'hierarchical' in self.algorithms:
            hierarchical_results = self._apply_hierarchical(features_scaled)
            if hierarchical_results:
                results['hierarchical'] = hierarchical_results

        return results

    def _apply_kmeans(self, features: np.ndarray) -> Optional[Dict]:
        """Apply K-means clustering with optimal k selection"""
        best_score = -1
        best_labels = None
        best_k = 2

        for k in self.n_clusters_range:
            if k >= len(features):
                continue

            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(features)

                # Calculate silhouette score
                if len(set(labels)) > 1:
                    score = silhouette_score(features, labels)
                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        best_k = k
            except Exception:
                continue

        if best_labels is not None and best_score > self.silhouette_threshold:
            return {
                'labels': best_labels,
                'n_clusters': best_k,
                'silhouette_score': best_score,
                'algorithm': 'kmeans'
            }

        return None

    def _apply_dbscan(self, features: np.ndarray) -> Optional[Dict]:
        """Apply DBSCAN clustering"""
        try:
            dbscan = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples)
            labels = dbscan.fit_predict(features)

            # Count clusters (excluding noise labeled as -1)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

            if n_clusters > 0:
                # Calculate silhouette score for non-noise points
                valid_labels = labels[labels != -1]
                if len(set(valid_labels)) > 1:
                    score = silhouette_score(features[labels != -1], valid_labels)
                else:
                    score = 0.0

                return {
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'silhouette_score': score,
                    'algorithm': 'dbscan',
                    'noise_points': np.sum(labels == -1)
                }
        except Exception:
            pass

        return None

    def _apply_gmm(self, features: np.ndarray) -> Optional[Dict]:
        """Apply Gaussian Mixture Model clustering"""
        best_score = -1
        best_labels = None
        best_n = 2

        for n in range(2, min(self.gmm_max_components + 1, len(features))):
            try:
                gmm = GaussianMixture(n_components=n, random_state=42)
                labels = gmm.fit_predict(features)

                # Calculate silhouette score
                if len(set(labels)) > 1:
                    score = silhouette_score(features, labels)
                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        best_n = n
            except Exception:
                continue

        if best_labels is not None and best_score > self.silhouette_threshold:
            return {
                'labels': best_labels,
                'n_clusters': best_n,
                'silhouette_score': best_score,
                'algorithm': 'gmm'
            }

        return None

    def _apply_hierarchical(self, features: np.ndarray) -> Optional[Dict]:
        """Apply hierarchical clustering (agglomerative)"""
        best_score = -1
        best_labels = None
        best_k = 2

        for k in self.n_clusters_range:
            if k >= len(features):
                continue

            try:
                hierarchical = AgglomerativeClustering(n_clusters=k)
                labels = hierarchical.fit_predict(features)

                # Calculate silhouette score
                if len(set(labels)) > 1:
                    score = silhouette_score(features, labels)
                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        best_k = k
            except Exception:
                continue

        if best_labels is not None and best_score > self.silhouette_threshold:
            return {
                'labels': best_labels,
                'n_clusters': best_k,
                'silhouette_score': best_score,
                'algorithm': 'hierarchical'
            }

        return None
    
    def _detect_behavioral_patterns(self, clustering_results: Dict[str, Dict],
                                  track_ids: List[int]) -> List[Dict]:
        """
        Detect behavioral patterns from clustering results

        Args:
            clustering_results: Results from clustering algorithms
            track_ids: List of track IDs corresponding to features

        Returns:
            List of detected pattern dictionaries
        """
        patterns = []

        for algorithm, result in clustering_results.items():
            labels = result['labels']
            n_clusters = result['n_clusters']
            score = result['silhouette_score']

            # Group tracks by cluster
            clusters = defaultdict(list)
            for i, label in enumerate(labels):
                if label != -1:  # Exclude noise points for DBSCAN
                    clusters[label].append(track_ids[i])

            # Analyze each cluster
            for cluster_id, cluster_tracks in clusters.items():
                if len(cluster_tracks) < self.min_cluster_size:
                    continue

                # Calculate cluster confidence
                confidence = min(0.95, score * 0.8 + (len(cluster_tracks) / len(track_ids)) * 0.2)

                if confidence < self.confidence_threshold:
                    continue

                # Determine pattern type based on algorithm and characteristics
                pattern_type = self._classify_pattern(algorithm, cluster_tracks, result)

                pattern = {
                    'algorithm': algorithm,
                    'cluster_id': cluster_id,
                    'tracks': cluster_tracks,
                    'size': len(cluster_tracks),
                    'confidence': confidence,
                    'pattern_type': pattern_type,
                    'silhouette_score': score,
                    'metadata': result
                }

                patterns.append(pattern)

        return patterns

    def _classify_pattern(self, algorithm: str, cluster_tracks: List[int], result: Dict) -> str:
        """
        Classify the type of behavioral pattern detected

        Args:
            algorithm: Clustering algorithm used
            cluster_tracks: Tracks in the cluster
            result: Clustering result details

        Returns:
            Pattern type description
        """
        size = len(cluster_tracks)

        if algorithm == 'dbscan':
            return f"Density-based cluster ({size} tracks)"
        elif algorithm == 'kmeans':
            return f"Partition-based cluster ({size} tracks, k={result['n_clusters']})"
        elif algorithm == 'gmm':
            return f"Probabilistic cluster ({size} tracks, components={result['n_clusters']})"
        elif algorithm == 'hierarchical':
            return f"Hierarchical cluster ({size} tracks, k={result['n_clusters']})"
        else:
            return f"Behavioral cluster ({size} tracks)"

    def _create_detection_events(self, patterns: List[Dict]) -> List[DetectionEvent]:
        """
        Create DetectionEvent objects from detected patterns

        Args:
            patterns: List of detected patterns

        Returns:
            List of DetectionEvent objects
        """
        detections = []
        timestamp = self.timer.time()

        for pattern in patterns:
            # Create description
            description = f"{pattern['pattern_type']} detected (confidence: {pattern['confidence']:.2f})"

            # Add algorithm-specific details
            if pattern['algorithm'] == 'dbscan':
                noise_info = pattern['metadata'].get('noise_points', 0)
                if noise_info > 0:
                    description += f" with {noise_info} noise points"

            # Create detection event
            detection = DetectionEvent(
                event_type=EventType.CLUSTERING.value,
                confidence=pattern['confidence'],
                track_ids=pattern['tracks'],
                description=description,
                timestamp=timestamp,
                metadata={
                    'algorithm': pattern['algorithm'],
                    'pattern_type': pattern['pattern_type'],
                    'cluster_size': pattern['size'],
                    'silhouette_score': pattern['silhouette_score'],
                    'frame_count': self.timer.frame
                }
            )

            detections.append(detection)

            # Store for debug overlay
            self.last_detection_messages.append((description, timestamp))

        return detections

    def analyze(self, tracked_objects: List[TrackedObject]) -> List[DetectionEvent]:
        """
        Analyze tracked objects for behavioral clustering patterns

        Args:
            tracked_objects: List of tracked object dictionaries

        Returns:
            List of DetectionEvent objects
        """
        # Extract behavioral features
        features, track_ids = self._extract_behavioral_features(tracked_objects)

        if len(features) < self.min_cluster_size:
            return []

        # Apply clustering algorithms
        clustering_results = self._apply_clustering_algorithms(features)

        if not clustering_results:
            return []

        # Detect behavioral patterns
        patterns = self._detect_behavioral_patterns(clustering_results, track_ids)

        # Calculate cluster visualization info
        self.current_clusters = []
        positions = {obj['track_id']: self.center_from_tlbr(obj['tlbr']) for obj in tracked_objects if 'track_id' in obj and 'tlbr' in obj}
        for pattern in patterns:
            pos_list = [positions[tid] for tid in pattern['tracks'] if tid in positions]
            if pos_list:
                centers = np.array(pos_list)
                center = np.mean(centers, axis=0)
                distances = np.linalg.norm(centers - center, axis=1)
                radius = np.max(distances) + 50  # padding
                pattern['center'] = (int(center[0]), int(center[1]))
                pattern['radius'] = int(radius)
                self.current_clusters.append(pattern)

        # Create detection events
        detections = self._create_detection_events(patterns)

        return detections

    def get_status(self) -> Dict:
        """Get current clustering detector status"""
        return {
            'detector_type': 'behavioral_clustering',
            'algorithms': self.algorithms,
            'active_tracks': len(self.track_histories),
            'feature_window': self.feature_window,
            'min_cluster_size': self.min_cluster_size,
            'silhouette_threshold': self.silhouette_threshold,
            'confidence_threshold': self.confidence_threshold,
            'depth_enabled': self.depth_enabled,
            'use_distance_invariant': self.use_distance_invariant,
            'frame_count': self.timer.frame,
            'parameters': {
                'n_clusters_range': self.n_clusters_range,
                'dbscan_eps': self.dbscan_eps,
                'dbscan_min_samples': self.dbscan_min_samples,
                'gmm_max_components': self.gmm_max_components
            }
        }

    def reset(self):
        """Reset all clustering state"""
        self.track_histories.clear()
        self.cluster_cache.clear()
        self.anomaly_scores.clear()
        self.last_detection_messages.clear()
        self.current_clusters.clear()