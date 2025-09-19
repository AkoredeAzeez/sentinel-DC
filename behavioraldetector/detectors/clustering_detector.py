"""
Clustering detection - identifies when multiple people group together.
"""
from typing import List, Dict, Set
from collections import defaultdict
import numpy as np

from .base_detector import BaseDetector, DetectionEvent
from utils import now_ts, dump_event


class ClusteringDetector(BaseDetector):
    """Detects when people cluster together"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize clustering detector
        
        Args:
            config: Configuration dictionary
            fps: Frames per second
        """
        super().__init__(config, fps)
        
        # Position tracking
        self.positions = defaultdict(lambda: [])
        self.clustering_state = {}
        
        # Configuration
        cluster_config = config.get('clustering', {})
        self.group_size = cluster_config.get('group_size', 2)
        self.radius_threshold = cluster_config.get('radius_px', 100)
        self.duration_threshold = cluster_config.get('duration_sec', 3.0)
    
    def update_positions(self, tracked_objects: List[Dict]):
        """Update current positions for all tracked objects"""
        self.update_frame_count()
        timestamp = now_ts()
        
        # Clear previous positions
        self.positions.clear()
        
        for obj in tracked_objects:
            track_id = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.positions[track_id] = [(cx, cy)]
    
    def find_clusters(self) -> List[List[int]]:
        """
        Find clusters of people within the radius threshold
        
        Returns:
            List of clusters, each cluster is a list of track IDs
        """
        if not self.positions:
            return []
        
        # Convert positions to numpy array for easier computation
        track_ids = list(self.positions.keys())
        if len(track_ids) < self.group_size:
            return []
        
        points = np.array([self.positions[tid][0] for tid in track_ids])
        n_points = len(points)
        
        # Find groups using simple proximity clustering
        clusters = []
        used_indices = set()
        
        for i in range(n_points):
            if i in used_indices:
                continue
            
            # Find all points within radius of this point
            distances = np.linalg.norm(points - points[i], axis=1)
            close_indices = np.where(distances <= self.radius_threshold)[0]
            
            if len(close_indices) >= self.group_size:
                cluster = [track_ids[idx] for idx in close_indices]
                clusters.append(cluster)
                used_indices.update(close_indices)
        
        return clusters
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """Analyze for clustering behavior"""
        self.update_positions(tracked_objects)
        events = []
        timestamp = now_ts()
        
        # Find current clusters
        clusters = self.find_clusters()
        
        # Process each cluster
        for cluster in clusters:
            cluster_key = tuple(sorted(cluster))
            
            if cluster_key not in self.clustering_state:
                # New cluster detected
                self.clustering_state[cluster_key] = timestamp
            else:
                # Check if cluster has been stable long enough
                cluster_duration = timestamp - self.clustering_state[cluster_key]
                
                if cluster_duration >= self.duration_threshold:
                    event = DetectionEvent(
                        event_type="clustering",
                        confidence=0.8,
                        track_ids=list(cluster),
                        description=f"Cluster of {len(cluster)} people detected for {cluster_duration:.1f}s",
                        timestamp=timestamp
                    )
                    events.append(event)
                    
                    # Log event
                    ev = {"type": "clustering", "members": list(cluster), "ts": timestamp}
                    dump_event(ev)
                    
                    # Remove from state to avoid duplicate alerts
                    del self.clustering_state[cluster_key]
        
        # Clean up old cluster states (clusters that no longer exist)
        current_cluster_keys = {tuple(sorted(cluster)) for cluster in clusters}
        old_keys = [key for key in self.clustering_state.keys() 
                   if key not in current_cluster_keys]
        
        for key in old_keys:
            del self.clustering_state[key]
        
        return events