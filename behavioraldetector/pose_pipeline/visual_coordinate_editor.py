"""
3D Visual Coordinate System Editor

Allows you to visually define the X, Y, Z coordinate system axes by:
1. Clicking on reference points in the video
2. Rotating the 3D axes using mouse/keyboard
3. Seeing live preview of the coordinate system

Axis Conventions:
- X: Left/Right (Red)
- Y: Up/Down (Green)  
- Z: Forward/Backward - Depth toward/away from camera (Blue)

Controls:
- Left-click + drag: Rotate axes
- Right-click: Reset view
- Scroll wheel: Rotate around Z
- Arrow keys: Fine-tune rotation
- WASD: Rotate X/Y axes
- Q/E: Rotate Z axis
- R: Reset to default
- S: Save and exit
- ESC: Cancel
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any, TYPE_CHECKING
from dataclasses import dataclass, field
import math

if TYPE_CHECKING:
    from pose_pipeline.coordinate_system import Coordinate3DConfig


@dataclass
class Axis3DState:
    """Current state of the 3D coordinate system."""
    # Rotation angles in degrees
    rotation_x: float = 0.0   # Pitch (rotation around X axis)
    rotation_y: float = 0.0   # Yaw (rotation around Y axis)  
    rotation_z: float = 0.0   # Roll (rotation around Z axis)
    
    # Unit vectors for each axis (computed from rotations)
    x_vector: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    y_vector: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))  # Y up in image = negative
    z_vector: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))   # Z toward camera
    
    # Reference points from video
    origin_point: Optional[Tuple[int, int]] = None
    x_ref_point: Optional[Tuple[int, int]] = None
    y_ref_point: Optional[Tuple[int, int]] = None
    
    def update_vectors(self):
        """Update axis vectors based on rotation angles."""
        # Convert to radians
        rx = np.radians(self.rotation_x)
        ry = np.radians(self.rotation_y)
        rz = np.radians(self.rotation_z)
        
        # Rotation matrices
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        
        # Combined rotation matrix (order: Z * Y * X)
        R = Rz @ Ry @ Rx
        
        # Apply to standard basis vectors
        # Standard image coordinates: X right, Y down, Z toward camera
        self.x_vector = R @ np.array([1.0, 0.0, 0.0])
        self.y_vector = R @ np.array([0.0, 1.0, 0.0])
        self.z_vector = R @ np.array([0.0, 0.0, 1.0])


class Visual3DCoordinateEditor:
    """
    3D Visual editor for defining coordinate system axes.
    """
    
    def __init__(self, video_source, frame_width: int, frame_height: int):
        self.video_source = video_source
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # 3D Axis state
        self.state = Axis3DState()
        self.state.update_vectors()
        
        # Mouse interaction state
        self.dragging = False
        self.last_mouse_pos = (0, 0)
        self.click_mode = 'origin'  # 'origin', 'x_ref', 'y_ref'
        
        # UI state
        self.preview_frame = None
        self.window_name = "3D Coordinate System Editor"
        self.saved = False
        
        # Colors (BGR)
        self.colors = {
            'x_axis': (0, 0, 255),      # Red for X
            'y_axis': (0, 255, 0),      # Green for Y
            'z_axis': (255, 0, 0),      # Blue for Z
            'x_neg': (100, 100, 200),   # Faded red for -X
            'y_neg': (100, 200, 100),   # Faded green for -Y
            'z_neg': (200, 100, 100),   # Faded blue for -Z
            'origin': (255, 255, 255),  # White for origin
            'text': (255, 255, 255),
            'bg': (30, 30, 30),
            'grid': (60, 60, 60),
        }
        
        # Axis display settings
        self.axis_length = 100
        self.widget_center = None  # Set on first render
    
    def run(self) -> Optional[Axis3DState]:
        """
        Run the visual editor.
        
        Returns:
            Axis3DState if saved, None if cancelled
        """
        # Open video to get a frame
        cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            print("Error: Could not open video source")
            return None
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("Error: Could not read frame from video")
            return None
        
        self.preview_frame = frame.copy()
        
        # Widget center position
        self.widget_center = (self.frame_width - 150, self.frame_height - 150)
        
        # Create window and set callbacks
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, min(1280, self.frame_width), min(720, self.frame_height))
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        
        self._print_instructions()
        
        while True:
            display = self._render_frame()
            cv2.imshow(self.window_name, display)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q') or key == 27:  # ESC or Q
                print("\nCancelled - using default coordinates")
                cv2.destroyWindow(self.window_name)
                return None
            
            elif key == ord('s'):  # Save
                self.saved = True
                print("\n3D Coordinates saved!")
                self._print_final_config()
                cv2.destroyWindow(self.window_name)
                return self.state
            
            elif key == ord('r'):  # Reset
                self._reset()
                print("Reset to default")
            
            # Arrow keys for Y rotation (yaw)
            elif key == 81:  # Left arrow
                self.state.rotation_y -= 5
                self.state.update_vectors()
            elif key == 83:  # Right arrow
                self.state.rotation_y += 5
                self.state.update_vectors()
            
            # Up/Down for X rotation (pitch)
            elif key == 82:  # Up arrow
                self.state.rotation_x -= 5
                self.state.update_vectors()
            elif key == 84:  # Down arrow
                self.state.rotation_x += 5
                self.state.update_vectors()
            
            # WASD for fine control
            elif key == ord('w'):
                self.state.rotation_x -= 2
                self.state.update_vectors()
            elif key == ord('a'):
                self.state.rotation_y -= 2
                self.state.update_vectors()
            elif key == ord('d'):
                self.state.rotation_y += 2
                self.state.update_vectors()
            
            # Q/E for Z rotation (roll)
            elif key == ord('e'):
                self.state.rotation_z += 5
                self.state.update_vectors()
            # Use 'z' for negative Z rotation since 'q' is quit
            elif key == ord('z'):
                self.state.rotation_z -= 5
                self.state.update_vectors()
            
            # Number presets
            elif key == ord('1'):
                self._set_preset('standard')
            elif key == ord('2'):
                self._set_preset('top_down')
            elif key == ord('3'):
                self._set_preset('side_view')
        
        cv2.destroyWindow(self.window_name)
        return self.state if self.saved else None
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if clicking on widget area for rotation
            if self.widget_center:
                dist = np.sqrt((x - self.widget_center[0])**2 + (y - self.widget_center[1])**2)
                if dist < 130:  # Within widget area
                    self.dragging = True
                    self.last_mouse_pos = (x, y)
                    return
            
            # Otherwise, set reference point
            if self.click_mode == 'origin':
                self.state.origin_point = (x, y)
                self.click_mode = 'x_ref'
                print(f"Origin set: ({x}, {y}) - Now click to define X direction")
            elif self.click_mode == 'x_ref':
                self.state.x_ref_point = (x, y)
                self.click_mode = 'y_ref'
                print(f"X reference set: ({x}, {y}) - Now click to define Y direction")
            elif self.click_mode == 'y_ref':
                self.state.y_ref_point = (x, y)
                self.click_mode = 'origin'
                print(f"Y reference set: ({x}, {y})")
                self._calculate_axes_from_points()
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
        
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            # Rotate based on mouse movement
            dx = x - self.last_mouse_pos[0]
            dy = y - self.last_mouse_pos[1]
            
            self.state.rotation_y += dx * 0.5
            self.state.rotation_x += dy * 0.5
            self.state.update_vectors()
            
            self.last_mouse_pos = (x, y)
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Reset reference points
            self.state.origin_point = None
            self.state.x_ref_point = None
            self.state.y_ref_point = None
            self.click_mode = 'origin'
            print("Reference points reset - click to set ORIGIN")
        
        elif event == cv2.EVENT_MOUSEWHEEL:
            # Scroll to rotate Z
            if flags > 0:
                self.state.rotation_z += 5
            else:
                self.state.rotation_z -= 5
            self.state.update_vectors()
    
    def _calculate_axes_from_points(self):
        """Calculate axes from reference points."""
        if not all([self.state.origin_point, self.state.x_ref_point, self.state.y_ref_point]):
            return
        
        origin = np.array(self.state.origin_point)
        x_ref = np.array(self.state.x_ref_point)
        y_ref = np.array(self.state.y_ref_point)
        
        # X axis direction (in 2D plane)
        x_dir = x_ref - origin
        x_len = np.linalg.norm(x_dir)
        if x_len > 10:
            x_dir = x_dir / x_len
        
        # Y axis direction (in 2D plane)
        y_dir = y_ref - origin
        y_len = np.linalg.norm(y_dir)
        if y_len > 10:
            y_dir = y_dir / y_len
        
        # Calculate rotation angles from these directions
        # X axis angle from horizontal
        x_angle = np.degrees(np.arctan2(x_dir[1], x_dir[0]))
        
        # This gives us the Z rotation (roll)
        self.state.rotation_z = x_angle
        
        self.state.update_vectors()
        print(f"Axes calculated from reference points")
        print(f"  Z rotation (roll): {self.state.rotation_z:.1f}°")
    
    def _reset(self):
        """Reset to default state."""
        self.state = Axis3DState()
        self.state.update_vectors()
        self.click_mode = 'origin'
    
    def _set_preset(self, preset: str):
        """Set a preset configuration."""
        if preset == 'standard':
            # Standard image coordinates
            self.state.rotation_x = 0
            self.state.rotation_y = 0
            self.state.rotation_z = 0
            print("Preset: Standard (X right, Y down, Z toward)")
        elif preset == 'top_down':
            # Top-down view (camera looking down)
            self.state.rotation_x = 90
            self.state.rotation_y = 0
            self.state.rotation_z = 0
            print("Preset: Top-down view")
        elif preset == 'side_view':
            # Side view
            self.state.rotation_x = 0
            self.state.rotation_y = 90
            self.state.rotation_z = 0
            print("Preset: Side view")
        
        self.state.update_vectors()
    
    def _render_frame(self) -> np.ndarray:
        """Render the frame with 3D axis visualization."""
        display = self.preview_frame.copy()
        
        # Draw semi-transparent overlay for info panel
        overlay = display.copy()
        cv2.rectangle(overlay, (10, 10), (380, 280), self.colors['bg'], -1)
        cv2.addWeighted(overlay, 0.8, display, 0.2, 0, display)
        
        # Draw info text
        y_offset = 35
        cv2.putText(display, "3D COORDINATE SYSTEM EDITOR", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
        
        y_offset += 35
        cv2.putText(display, f"Rotation: X={self.state.rotation_x:.0f}  Y={self.state.rotation_y:.0f}  Z={self.state.rotation_z:.0f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        y_offset += 30
        cv2.putText(display, "Axis Vectors:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        y_offset += 22
        x_str = f"X: ({self.state.x_vector[0]:+.2f}, {self.state.x_vector[1]:+.2f}, {self.state.x_vector[2]:+.2f})"
        cv2.putText(display, x_str, (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors['x_axis'], 1)
        
        y_offset += 20
        y_str = f"Y: ({self.state.y_vector[0]:+.2f}, {self.state.y_vector[1]:+.2f}, {self.state.y_vector[2]:+.2f})"
        cv2.putText(display, y_str, (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors['y_axis'], 1)
        
        y_offset += 20
        z_str = f"Z: ({self.state.z_vector[0]:+.2f}, {self.state.z_vector[1]:+.2f}, {self.state.z_vector[2]:+.2f})"
        cv2.putText(display, z_str, (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors['z_axis'], 1)
        
        y_offset += 30
        cv2.putText(display, "Controls:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        y_offset += 20
        cv2.putText(display, "Drag widget to rotate | Scroll for Z", (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        y_offset += 18
        cv2.putText(display, "Arrows/WASD: rotate | Z/E: roll", (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        y_offset += 18
        cv2.putText(display, "1/2/3: presets | R: reset | S: SAVE", (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        
        # Draw reference points if set
        if self.state.origin_point:
            cv2.circle(display, self.state.origin_point, 8, self.colors['origin'], -1)
            cv2.putText(display, "O", (self.state.origin_point[0] + 12, self.state.origin_point[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['origin'], 2)
        
        if self.state.x_ref_point:
            cv2.circle(display, self.state.x_ref_point, 8, self.colors['x_axis'], -1)
            cv2.putText(display, "X", (self.state.x_ref_point[0] + 12, self.state.x_ref_point[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['x_axis'], 2)
            if self.state.origin_point:
                cv2.line(display, self.state.origin_point, self.state.x_ref_point, 
                        self.colors['x_axis'], 2, cv2.LINE_AA)
        
        if self.state.y_ref_point:
            cv2.circle(display, self.state.y_ref_point, 8, self.colors['y_axis'], -1)
            cv2.putText(display, "Y", (self.state.y_ref_point[0] + 12, self.state.y_ref_point[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['y_axis'], 2)
            if self.state.origin_point:
                cv2.line(display, self.state.origin_point, self.state.y_ref_point,
                        self.colors['y_axis'], 2, cv2.LINE_AA)
        
        # Draw 3D axis widget
        self._draw_3d_axis_widget(display)
        
        # Draw click mode indicator
        mode_colors = {'origin': self.colors['origin'], 'x_ref': self.colors['x_axis'], 'y_ref': self.colors['y_axis']}
        mode_text = f"Click to set: {self.click_mode.upper().replace('_', ' ')}"
        cv2.putText(display, mode_text, (self.frame_width - 280, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_colors.get(self.click_mode, self.colors['text']), 2)
        
        return display
    
    def _draw_3d_axis_widget(self, frame: np.ndarray):
        """Draw the 3D axis orientation widget."""
        cx, cy = self.widget_center
        length = self.axis_length
        
        # Draw background circle
        cv2.circle(frame, (cx, cy), length + 30, self.colors['bg'], -1)
        cv2.circle(frame, (cx, cy), length + 30, (80, 80, 80), 2)
        
        # Calculate 3D endpoints and project to 2D
        def project(vec_3d):
            # Simple projection: x maps to screen x, y maps to screen y
            # z gives depth effect (scale and offset)
            scale = 1.0 + vec_3d[2] * 0.3  # Z affects size
            x_2d = cx + int(vec_3d[0] * length * scale)
            y_2d = cy + int(vec_3d[1] * length * scale)
            return (x_2d, y_2d), scale
        
        # Axis endpoints
        x_end, x_scale = project(self.state.x_vector)
        y_end, y_scale = project(self.state.y_vector)
        z_end, z_scale = project(self.state.z_vector)
        
        # Negative axis endpoints (shorter)
        x_neg_end, _ = project(-self.state.x_vector * 0.4)
        y_neg_end, _ = project(-self.state.y_vector * 0.4)
        z_neg_end, _ = project(-self.state.z_vector * 0.4)
        
        # Sort axes by Z depth for proper draw order (back to front)
        axes = [
            ('x', self.state.x_vector[2], x_end, x_neg_end, self.colors['x_axis'], self.colors['x_neg'], 'X'),
            ('y', self.state.y_vector[2], y_end, y_neg_end, self.colors['y_axis'], self.colors['y_neg'], 'Y'),
            ('z', self.state.z_vector[2], z_end, z_neg_end, self.colors['z_axis'], self.colors['z_neg'], 'Z'),
        ]
        axes.sort(key=lambda a: a[1])  # Sort by Z (draw back-to-front)
        
        # Draw axes
        for name, z_depth, end, neg_end, color, neg_color, label in axes:
            # Draw negative direction (dashed/thin)
            cv2.line(frame, (cx, cy), neg_end, neg_color, 1, cv2.LINE_AA)
            
            # Draw positive direction
            thickness = 3 if z_depth > 0 else 2  # Thicker if coming toward viewer
            cv2.arrowedLine(frame, (cx, cy), end, color, thickness, cv2.LINE_AA, tipLength=0.15)
            
            # Draw label
            label_offset = 15
            lx = end[0] + (label_offset if end[0] > cx else -label_offset - 10)
            ly = end[1] + (label_offset if end[1] > cy else -label_offset)
            cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw origin
        cv2.circle(frame, (cx, cy), 5, self.colors['origin'], -1)
        
        # Draw coordinate labels
        cv2.putText(frame, "3D Axes", (cx - 30, cy + length + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
    
    def _print_instructions(self):
        """Print instructions to console."""
        print("\n" + "=" * 60)
        print("3D COORDINATE SYSTEM EDITOR")
        print("=" * 60)
        print()
        print("Define your 3D coordinate axes (X, Y, Z):")
        print()
        print("AXES:")
        print("  X (Red)   : Left/Right")
        print("  Y (Green) : Up/Down")
        print("  Z (Blue)  : Forward/Backward (depth)")
        print()
        print("MOUSE:")
        print("  Left-click + drag on widget: Rotate axes")
        print("  Left-click on video: Set reference points")
        print("  Right-click: Reset reference points")
        print("  Scroll wheel: Rotate around Z (roll)")
        print()
        print("KEYBOARD:")
        print("  Arrows   : Rotate axes (5 deg)")
        print("  W/A/S/D  : Fine rotation (2 deg)")
        print("  Z / E    : Roll left/right")
        print("  1        : Standard preset (X right, Y down)")
        print("  2        : Top-down view preset")
        print("  3        : Side view preset")
        print("  R        : Reset to default")
        print("  S        : SAVE and exit")
        print("  Q / ESC  : Cancel")
        print()
        print("=" * 60)
    
    def _print_final_config(self):
        """Print the final configuration."""
        print("\n" + "=" * 60)
        print("SAVED 3D COORDINATE CONFIGURATION")
        print("=" * 60)
        print(f"Rotation angles: X={self.state.rotation_x:.1f} deg  Y={self.state.rotation_y:.1f} deg  Z={self.state.rotation_z:.1f} deg")
        print()
        print("Axis vectors:")
        print(f"  X: [{self.state.x_vector[0]:+.3f}, {self.state.x_vector[1]:+.3f}, {self.state.x_vector[2]:+.3f}]")
        print(f"  Y: [{self.state.y_vector[0]:+.3f}, {self.state.y_vector[1]:+.3f}, {self.state.y_vector[2]:+.3f}]")
        print(f"  Z: [{self.state.z_vector[0]:+.3f}, {self.state.z_vector[1]:+.3f}, {self.state.z_vector[2]:+.3f}]")
        print("=" * 60)


def run_visual_editor(video_source, frame_width: int, frame_height: int) -> Optional[Axis3DState]:
    """
    Convenience function to run the 3D visual editor.
    
    Returns:
        Axis3DState if saved, None if cancelled
    """
    editor = Visual3DCoordinateEditor(video_source, frame_width, frame_height)
    return editor.run()


def axis_state_to_config(state: Axis3DState) -> 'Coordinate3DConfig':
    """Convert Axis3DState to Coordinate3DConfig."""
    from pose_pipeline.coordinate_system import Coordinate3DConfig
    
    return Coordinate3DConfig(
        x_vector=tuple(state.x_vector),
        y_vector=tuple(state.y_vector),
        z_vector=tuple(state.z_vector),
        rotation_x=state.rotation_x,
        rotation_y=state.rotation_y,
        rotation_z=state.rotation_z,
    )
