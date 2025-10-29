import cv2
import numpy as np
from typing import List, Tuple, Optional
import re

from geofence import Geofence

class InteractiveGeofenceCreator:
    def __init__(self, source, frame_width=640, frame_height=480):
        self.source = source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.points = []
        self.drawing = False
        self.window_name = "Draw Geofence - Click to add points, Press D to finish, 'R' to reset"

    def _is_live_source(self, source) -> bool:
        """Check if the source is a live stream (webcam, RTSP, etc.)"""
        if isinstance(source, int):
            return True  # Webcam index
        if isinstance(source, str):
            # Check for common live source patterns
            live_patterns = [
                r'^rtsp://',  # RTSP streams
                r'^http://',  # HTTP streams
                r'^https://', # HTTPS streams
                r'^udp://',   # UDP streams
                r'^tcp://',   # TCP streams
                r'^0$',       # Webcam index 0
                r'^[1-9]\d*$' # Other webcam indices
            ]
            return any(re.match(pattern, source) for pattern in live_patterns)
        return False

    def _highgui_available(self) -> bool:
        """Check if OpenCV highgui (namedWindow, imshow) is available.
        Try to create and destroy a temporary window; if it raises, assume headless.
        """
        try:
            # Try create/destroy a temporary window
            cv2.namedWindow(self.window_name)
            cv2.destroyWindow(self.window_name)
            return True
        except Exception:
            return False

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing points"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            print(f"Added point {len(self.points)}: ({x}, {y})")
            
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from the video source"""
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"Error: Could not open video source: {self.source}")
            return None
            
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("Error: Could not read frame from video source")
            return None
            
        return frame
    
    def get_live_frame(self) -> Optional[np.ndarray]:
        """Get a frame from a live source (webcam, stream, etc.)"""
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"Error: Could not open live source: {self.source}")
            return None
        
        # Set buffer size to 1 for live sources to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Read a few frames to get the latest one
        frame = None
        for _ in range(5):
            ret, frame = cap.read()
            if not ret:
                break
        
        cap.release()
        
        if frame is None:
            print("Error: Could not read frame from live source")
            return None
            
        return frame
    
    def draw_points_and_lines(self, frame: np.ndarray) -> np.ndarray:
        """Display the current points and connecting lines on the frame"""
        display_frame = frame.copy()
        
        # Draw all points
        for i, point in enumerate(self.points):
            cv2.circle(display_frame, point, 5, (0, 255, 0), -1)
            cv2.putText(display_frame, str(i+1), (point[0] + 8, point[1] + 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw connecting lines if we have at least 2 points
        if len(self.points) >= 2:
            for i in range(len(self.points)):
                start_point = self.points[i]
                end_point = self.points[(i + 1) % len(self.points)]
                cv2.line(display_frame, start_point, end_point, (0, 255, 0), 2)
        
        # Add instructions
        cv2.putText(display_frame, "Click to add points", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press D to finish, Rto reset", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Points: {len(self.points)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return display_frame
    
    def _create_geofence_for_live(self) -> Optional[List[Tuple[int, int]]]:
        print("=== Interactive Geofence Creation (Live Source) ===")
        print("Instructions:")
        print("- Click on the live feed to add points")
        print("- Press 'D' to finish and create the geofence")
        print("- Press 'R' to reset and start over")
        print("- Press ESC to cancel")
        print("=======================\n")
        
        # If GUI isn't available (headless), bail out gracefully
        if not self._highgui_available():
            print("Interactive geofence disabled: OpenCV GUI (highgui) not available in this environment.")
            print("Use a preconfigured geofence file or run on a machine with GUI support.")
            return None

        # For live sources, we need to continuously capture frames
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"Error: Could not open live source: {self.source} {type(self.source)}")
            return None
        
        # Set buffer size to 1 for live sources
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Set up the window and mouse callback
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from live source")
                break
            
            # Resize frame if needed
            if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))
            
            display_frame = self.draw_points_and_lines(frame)
            cv2.imshow(self.window_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('d') or key == ord('D'):
                if len(self.points) >= 3:
                    print(f"\nGeofence created with {len(self.points)} points!")
                    cap.release()
                    cv2.destroyAllWindows()
                    return self.points.copy()
                else:
                    print("Need at least 3 points to create a geofence!")
                    
            elif key == ord('r') or key == ord('R'):
                self.points = []
                print("Reset - starting over...")
                
            elif key == 27:  # ESC key
                print("Cancelled geofence creation")
                cap.release()
                cv2.destroyAllWindows()
                return None
        
        cap.release()
        cv2.destroyAllWindows()
        return None

    def _create_geofence_for_video(self) -> Optional[List[Tuple[int, int]]]:
        # For video files, capture a single frame
        print("=== Interactive Geofence Creation (Video File) ===")
        print("Instructions:")
        print("- Click on the frame to add points")
        print("- Press 'D' to finish and create the geofence")
        print("- Press 'R' to reset and start over")
        print("- Press ESC to cancel")
        print("=======================\n")
        
        # Capture a frame from the video source
        frame = self.capture_frame()
        if frame is None:
            return None
            
        # Resize frame if needed
        if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
            frame = cv2.resize(frame, (self.frame_width, self.frame_height))
        
        # If GUI isn't available (headless), bail out gracefully
        if not self._highgui_available():
            print("Interactive geofence disabled: OpenCV GUI (highgui) not available in this environment.")
            print("Use a preconfigured geofence file or run on a machine with GUI support.")
            return None

        # Set up the window and mouse callback
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        while True:
            display_frame = self.draw_points_and_lines(frame)
            cv2.imshow(self.window_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('d') or key == ord('D'):
                if len(self.points) >= 3:
                    print(f"\nGeofence created with {len(self.points)} points!")
                    cv2.destroyAllWindows()
                    return self.points.copy()
                else:
                    print("Need at least 3 points to create a geofence!")
                    
            elif key == ord('r') or key == ord('R'):
                self.points = []
                print("Reset - starting over...")
                
            elif key == 27:  # ESC key
                print("Cancelled geofence creation")
                cv2.destroyAllWindows()
                return None
        
        cv2.destroyAllWindows()
        return None

    def create_geofence(self) -> Optional[List[Tuple[int, int]]]:
        """Interactive geofence creation using mouse clicks"""
        # Quick guard: if highgui not available, do not attempt interactive creation
        if not self._highgui_available():
            print("Interactive geofence disabled: OpenCV GUI not available in this environment.")
            return None

        if self._is_live_source(self.source):
            return self._create_geofence_for_live()
        else:
            return self._create_geofence_for_video()

class InteractivePolygonGeofence(Geofence):
    """Polygon geofence that can be created interactively"""
    def __init__(self, source, frame_width=640, frame_height=480):
        super().__init__(frame_width, frame_height)
        self.source = source
        
    def create_interactively(self) -> bool:
        """Create the geofence interactively by drawing on a frame"""
        creator = InteractiveGeofenceCreator(self.source, self.frame_width, self.frame_height)
        self.points = creator.create_geofence()
        return self.points is not None
     