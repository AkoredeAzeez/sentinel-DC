import cv2
import numpy as np

class Geofence:
    def __init__(self, frame_width=640, frame_height=480):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.points = []
    
    def draw_geofence(self, frame):
        """Draw the geofence on the frame"""
        if not self.points or len(self.points) < 3:
            return
            
        points = np.array(self.points, np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [points], (0, 255, 0))
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        cv2.polylines(frame, [points], True, (0, 255, 0), 2)
        
        for i, point in enumerate(self.points):
            cv2.circle(frame, point, 5, (0, 255, 0), -1)
            cv2.putText(frame, str(i), (point[0] + 8, point[1] + 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def point_within(self, point) -> bool:
        """Check if a point is within the polygon using ray casting algorithm"""
        if not self.points or len(self.points) < 3:
            return False
            
        x, y = point
        n = len(self.points)
        inside = False
        p1x, p1y = self.points[0]
        
        for i in range(1, n + 1):
            p2x, p2y = self.points[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or x <= xinters:
                                inside = not inside
                        elif p1x == p2x:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside