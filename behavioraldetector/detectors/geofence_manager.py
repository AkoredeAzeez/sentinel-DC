"""
Geofence management for door and area-based detection.
"""
from typing import List, Tuple, Optional
import numpy as np
import cv2
from geofence import Geofence
from geofence.geofence1 import InteractivePolygonGeofence


class GeofenceManager:
    """Manages door geofence setup and operations"""
    
    def __init__(self, frame_width: int = 640, frame_height: int = 480):
        """
        Initialize geofence manager
        
        Args:
            frame_width: Frame width for geofence coordinates
            frame_height: Frame height for geofence coordinates
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.door_geofence = None
        
    def setup_interactive_geofence(self, video_source) -> bool:
        """
        Setup door geofence interactively using video source
        
        Args:
            video_source: Video source for interactive creation
            
        Returns:
            True if successful, False otherwise
        """
        if not video_source:
            print("No video source provided for interactive geofence creation")
            return False
            
        print("Setting up door geofence interactively...")
        interactive_geofence = InteractivePolygonGeofence(
            video_source, 
            self.frame_width, 
            self.frame_height
        )
        
        if interactive_geofence.create_interactively():
            self.door_geofence = interactive_geofence
            points_count = len(self.door_geofence.points) if self.door_geofence.points else 0
            print(f"Door geofence created successfully with {points_count} points")
            return True
        else:
            print("Failed to create door geofence interactively")
            return False
    
    def set_geofence_points(self, points: List[Tuple[int, int]]):
        """
        Set door geofence points manually
        
        Args:
            points: List of (x, y) coordinate tuples defining the geofence polygon
        """
        if not self.door_geofence:
            self.door_geofence = Geofence(self.frame_width, self.frame_height)
        self.door_geofence.points = points
        print(f"Door geofence updated with {len(points)} points")
    
    def check_bbox_geofence_overlap(self, tlbr: Tuple[float, float, float, float]) -> float:
        """
        Check what percentage of bbox edge points are inside the geofence
        
        Args:
            tlbr: [top, left, bottom, right] coordinates
            
        Returns:
            Percentage of edge points inside geofence (0.0 to 1.0)
        """
        if not self.door_geofence or not self.door_geofence.points:
            return 0.0
            
        # Generate points along the edges of the bbox
        top, left, bottom, right = tlbr
        num_points = 20  # Number of points to check per edge
        
        edge_points = []
        # Top edge
        for x in np.linspace(left, right, num_points):
            edge_points.append((int(x), int(top)))
        # Bottom edge
        for x in np.linspace(left, right, num_points):
            edge_points.append((int(x), int(bottom)))
        # Left edge
        for y in np.linspace(top, bottom, num_points):
            edge_points.append((int(left), int(y)))
        # Right edge
        for y in np.linspace(top, bottom, num_points):
            edge_points.append((int(right), int(y)))
            
        # Count points inside geofence
        points_inside = sum(1 for point in edge_points 
                          if self.door_geofence.point_within(point))
        return points_inside / len(edge_points) if edge_points else 0.0
    
    def is_point_in_geofence(self, x: int, y: int) -> bool:
        """
        Check if a point is inside the door geofence
        
        Args:
            x, y: Point coordinates
            
        Returns:
            True if point is inside geofence, False otherwise
        """
        if not self.door_geofence or not self.door_geofence.points:
            return False
        
        return self.door_geofence.point_within((x, y))
    
    def draw_geofence(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw the door geofence on a frame for visualization
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with geofence drawn
        """
        if not self.door_geofence or not self.door_geofence.points:
            return frame
        
        # Use the geofence's built-in draw method
        self.door_geofence.draw_geofence(frame)
        
        # Add door zone label
        if len(self.door_geofence.points) > 0:
            center_x = int(np.mean([p[0] for p in self.door_geofence.points]))
            center_y = int(np.mean([p[1] for p in self.door_geofence.points]))
            cv2.putText(frame, "DOOR ZONE", (center_x - 40, center_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def is_geofence_defined(self) -> bool:
        """Check if geofence is properly defined"""
        return self.door_geofence is not None and self.door_geofence.points is not None