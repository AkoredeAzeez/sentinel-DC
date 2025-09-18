"""
Clustering Detection Module
Handles detection of people clustering or gathering in groups
"""

import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Optional
from utils import now_ts

@dataclass
class ClusteringDetection:
    """Detection result for clustering behaviors"""
    detected: bool
    confidence: float
    event_type: str
    track_ids: List[int]
    description: str
    metadata: Optional[Dict] = None

class ClusteringDetector:
    """Detects when people form clusters or gather in groups"""
    
    def __init__(self, cfg, fps):
        """
        Initialize ClusteringDetector
        
        Args:
            cfg: Configuration dictionary with clustering parameters
            fps: Frames per second for time calculations
        """
        self.cfg = cfg.get('clustering', {})
        self.fps = fps
        self.clustering_state = {}
        
        # Clustering parameters
        self.group_size = self.cfg.get('group_size', 2)
        self.radius_px = self.cfg.get('radius_px', 100)
        self.duration_sec = self.cfg.get('duration_sec', 3.0)
        self.time_threshold = self.cfg.get('time_threshold', 120.0)
        
        # Tracking state
        self.current_clusters = {}
        self.cluster_history = defaultdict(list)
    
    def find_clusters(self, positions) -> List[List[int]]:
        """
        Find clusters of people based on proximity
        
        Args:
            positions: Dictionary of {track_id: deque of (x, y, timestamp) tuples}
            
        Returns:
            List of clusters, where each cluster is a list of track_ids
        """
        pts = []
        tids = []
        
        # Extract current positions
        for tid, hist in positions.items():
            if not hist:
                continue
            x, y, _ = hist[-1]  # Get most recent position
            pts.append((x, y))
            tids.append(tid)
        
        if len(pts) < self.group_size:
            return []
        
        pts = np.array(pts)
        n = len(pts)
        groups = []
        used = set()
        
        # Find clusters using proximity
        for i in range(n):
            if tids[i] in used:
                continue
                
            # Calculate distances from current point to all others
            dists = np.linalg.norm(pts - pts[i], axis=1)
            close_idx = np.where(dists <= self.radius_px)[0]
            
            if len(close_idx) >= self.group_size:
                group = [tids[j] for j in close_idx]
                groups.append(group)
                used.update(group)
        
        return groups
    
    def analyze_cluster_stability(self, cluster_key, timestamp) -> float:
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
        
        # Calculate stability based on duration and consistency
        duration_score = min(1.0, duration / self.duration_sec)
        
        # Check for consistency (how often was this cluster detected recently)
        recent_detections = sum(1 for t in history if timestamp - t < 10.0)  # Last 10 seconds
        consistency_score = min(1.0, recent_detections / 5.0)  # Normalize to 5 detections
        
        return (duration_score * 0.7 + consistency_score * 0.3)
    
    def calculate_cluster_metrics(self, cluster, positions) -> Dict:
        """
        Calculate various metrics for a cluster
        
        Args:
            cluster: List of track_ids in the cluster
            positions: Position history for all tracks
            
        Returns:
            Dictionary of cluster metrics
        """
        if not cluster:
            return {}
        
        # Get current positions
        current_positions = []
        for tid in cluster:
            if tid in positions and positions[tid]:
                x, y, _ = positions[tid][-1]
                current_positions.append((x, y))
        
        if not current_positions:
            return {}
        
        positions_array = np.array(current_positions)
        
        # Calculate cluster center
        center = np.mean(positions_array, axis=0)
        
        # Calculate cluster spread (max distance from center)
        distances_from_center = np.linalg.norm(positions_array - center, axis=1)
        max_spread = np.max(distances_from_center)
        avg_spread = np.mean(distances_from_center)
        
        # Calculate cluster density
        area = np.pi * (max_spread ** 2) if max_spread > 0 else 1.0
        density = len(cluster) / area
        
        return {
            'center': tuple(center),
            'max_spread': float(max_spread),
            'avg_spread': float(avg_spread),
            'density': float(density),
            'size': len(cluster)
        }
    
    def detect_clustering_patterns(self, clusters, positions, timestamp) -> List[str]:
        """
        Detect specific clustering patterns
        
        Args:
            clusters: List of current clusters
            positions: Position history
            timestamp: Current timestamp
            
        Returns:
            List of detected pattern descriptions
        """
        patterns = []
        
        for cluster in clusters:
            if len(cluster) < self.group_size:
                continue
                
            metrics = self.calculate_cluster_metrics(cluster, positions)
            if not metrics:
                continue
            
            # Dense clustering pattern
            if metrics['density'] > 0.02:  # High density threshold
                patterns.append(f"Dense cluster of {len(cluster)} people")
            
            # Large group pattern
            if len(cluster) >= 5:
                patterns.append(f"Large group formation ({len(cluster)} people)")
            
            # Tight formation pattern
            if metrics['max_spread'] < 50:  # Very close together
                patterns.append(f"Tight formation ({metrics['max_spread']:.1f}px spread)")
            
            # Dispersed but connected pattern
            if metrics['max_spread'] > 150 and len(cluster) >= 4:
                patterns.append(f"Dispersed group ({len(cluster)} people over {metrics['max_spread']:.1f}px)")
        
        return patterns
    
    def cleanup_old_states(self, current_clusters, timestamp):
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
        
        # Remove old states
        old_keys = list(self.clustering_state.keys())
        for key in old_keys:
            if key not in current_keys:
                # Check if it's been inactive for too long
                if timestamp - self.clustering_state[key] > self.time_threshold:
                    del self.clustering_state[key]
        
        # Clean up history
        cutoff_time = timestamp - self.time_threshold
        for key in list(self.cluster_history.keys()):
            # Remove old entries from history
            self.cluster_history[key] = [
                t for t in self.cluster_history[key] if t > cutoff_time
            ]
            # Remove empty histories
            if not self.cluster_history[key] and key not in current_keys:
                del self.cluster_history[key]
    
    def detect(self, positions) -> List[ClusteringDetection]:
        """
        Main detection method for clustering behaviors
        
        Args:
            positions: Dictionary of {track_id: deque of (x, y, timestamp) tuples}
            
        Returns:
            List of ClusteringDetection objects
        """
        detections = []
        timestamp = now_ts()
        
        # Find current clusters
        clusters = self.find_clusters(positions)
        
        if not clusters:
            # Clean up old states when no clusters are present
            self.cleanup_old_states([], timestamp)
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
                    # Calculate cluster metrics
                    metrics = self.calculate_cluster_metrics(cluster, positions)
                    stability = self.analyze_cluster_stability(cluster_key, timestamp)
                    patterns = self.detect_clustering_patterns([cluster], positions, timestamp)
                    
                    # Determine confidence based on various factors
                    base_confidence = 0.6
                    
                    # Increase confidence for larger groups
                    size_bonus = min(0.2, (len(cluster) - self.group_size) * 0.05)
                    
                    # Increase confidence for stable clusters
                    stability_bonus = stability * 0.15
                    
                    # Increase confidence for tight formations
                    if metrics and metrics['max_spread'] < 80:
                        density_bonus = 0.1
                    else:
                        density_bonus = 0.0
                    
                    confidence = min(0.95, base_confidence + size_bonus + stability_bonus + density_bonus)
                    
                    # Create description
                    description_parts = [
                        f"Cluster of {len(cluster)} people detected for {cluster_duration:.1f}s"
                    ]
                    
                    if metrics:
                        description_parts.append(f"(spread: {metrics['max_spread']:.1f}px)")
                    
                    if patterns:
                        description_parts.extend(patterns)
                    
                    description = " - ".join(description_parts)
                    
                    # Create detection
                    detection = ClusteringDetection(
                        detected=True,
                        confidence=confidence,
                        event_type="clustering",
                        track_ids=cluster,
                        description=description,
                        metadata={
                            'duration': cluster_duration,
                            'stability': stability,
                            'metrics': metrics,
                            'patterns': patterns,
                            'cluster_key': cluster_key
                        }
                    )
                    
                    detections.append(detection)
        
        # Clean up old states
        self.cleanup_old_states(clusters, timestamp)
        
        return detections
    
    def get_status(self) -> Dict:
        """Get current clustering detector status"""
        timestamp = now_ts()
        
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
            'active_clusters': len(self.clustering_state),
            'cluster_details': active_clusters,
            'total_history_entries': sum(len(h) for h in self.cluster_history.values()),
            'parameters': {
                'group_size': self.group_size,
                'radius_px': self.radius_px,
                'duration_sec': self.duration_sec
            }
        }
    
    def reset(self):
        """Reset all clustering state"""
        self.clustering_state.clear()
        self.cluster_history.clear()
        self.current_clusters.clear()