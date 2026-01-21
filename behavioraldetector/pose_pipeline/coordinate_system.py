"""
Coordinate System Configuration for Pose Detection.

Define your axis orientation ONCE, and all detection logic will use it consistently.
This prevents confusion between different coordinate conventions.

USAGE:
    from pose_pipeline.coordinate_system import CoordinateConfig, get_coordinator
    
    # Option 1: Use standard image coordinates (default)
    coord = get_coordinator('image')
    
    # Option 2: Use mathematical coordinates  
    coord = get_coordinator('math')
    
    # Option 3: Define custom axis vectors
    coord = CoordinateConfig.from_vectors(
        up_vector=(0, -1),       # Which direction is "up" in your data
        right_vector=(1, 0),     # Which direction is "right" in your data
    )
    
    # Option 4: Rotate from standard by angle
    coord = CoordinateConfig.from_rotation(angle_degrees=0)  # 0 = standard, 90 = rotated
    
    # Option 5: Use 3D Visual Editor (recommended)
    # Run main.py and select "3D VISUAL EDITOR" option
"""

from dataclasses import dataclass, field
from typing import Literal, Tuple, Optional, List
import numpy as np


@dataclass
class CoordinateConfig:
    """
    Coordinate system configuration with custom axis support.
    
    Core concept: Define what "UP" and "RIGHT" mean in your coordinate system.
    All spatial calculations will reference these vectors.
    
    Attributes:
        up_vector: Unit vector pointing UPWARD in your coordinates
        right_vector: Unit vector pointing RIGHT in your coordinates
        forward_vector: Unit vector pointing TOWARD camera (for 3D)
        origin: Where (0,0) is conceptually located
        frame_height: Frame height in pixels (for transforms)
        frame_width: Frame width in pixels
    """
    up_vector: Tuple[float, float] = (0, -1)      # Default: Y decreases = up (image coords)
    right_vector: Tuple[float, float] = (1, 0)    # Default: X increases = right
    forward_vector: Tuple[float, float, float] = (0, 0, 1)  # Default: Z increases = toward camera
    origin: Literal['top_left', 'bottom_left', 'center'] = 'top_left'
    frame_height: Optional[int] = None
    frame_width: Optional[int] = None
    
    # Derived vectors (computed on init)
    _up: np.ndarray = field(default=None, repr=False)
    _right: np.ndarray = field(default=None, repr=False)
    _down: np.ndarray = field(default=None, repr=False)
    _left: np.ndarray = field(default=None, repr=False)
    
    def __post_init__(self):
        """Normalize and validate vectors."""
        # Normalize up vector
        up = np.array(self.up_vector, dtype=float)
        if np.linalg.norm(up) > 0:
            self._up = up / np.linalg.norm(up)
        else:
            self._up = np.array([0, -1])
        
        # Normalize right vector
        right = np.array(self.right_vector, dtype=float)
        if np.linalg.norm(right) > 0:
            self._right = right / np.linalg.norm(right)
        else:
            self._right = np.array([1, 0])
        
        # Derived vectors
        self._down = -self._up
        self._left = -self._right
        
        # Validate orthogonality
        dot = np.dot(self._up, self._right)
        if abs(dot) > 0.1:
            print(f"WARNING: up_vector and right_vector are not orthogonal (dot={dot:.2f})")
    
    # ==================== FACTORY METHODS ====================
    
    @classmethod
    def from_vectors(cls, up_vector: Tuple[float, float], 
                     right_vector: Tuple[float, float] = None,
                     **kwargs) -> 'CoordinateConfig':
        """
        Create coordinate system from axis vectors.
        
        Args:
            up_vector: Direction that represents "up" (e.g., (0, -1) for image coords)
            right_vector: Direction that represents "right" (default: perpendicular to up)
        
        Examples:
            # Standard image coordinates (Y down)
            coord = CoordinateConfig.from_vectors(up_vector=(0, -1))
            
            # Mathematical coordinates (Y up)
            coord = CoordinateConfig.from_vectors(up_vector=(0, 1))
            
            # Rotated 45 degrees
            coord = CoordinateConfig.from_vectors(up_vector=(-0.707, -0.707))
        """
        up = np.array(up_vector, dtype=float)
        up = up / np.linalg.norm(up)
        
        if right_vector is None:
            # Compute perpendicular vector (rotate 90° clockwise)
            right = np.array([up[1], -up[0]])
        else:
            right = np.array(right_vector, dtype=float)
            right = right / np.linalg.norm(right)
        
        return cls(up_vector=tuple(up), right_vector=tuple(right), **kwargs)
    
    @classmethod
    def from_rotation(cls, angle_degrees: float, base: str = 'image', **kwargs) -> 'CoordinateConfig':
        """
        Create coordinate system by rotating from a base system.
        
        Args:
            angle_degrees: Rotation angle (positive = counter-clockwise)
            base: Base system to rotate from ('image' or 'math')
        
        Examples:
            # Standard image (no rotation)
            coord = CoordinateConfig.from_rotation(0)
            
            # Rotated 90° counter-clockwise
            coord = CoordinateConfig.from_rotation(90)
            
            # Camera tilted 15° to the right
            coord = CoordinateConfig.from_rotation(-15)
        """
        angle_rad = np.radians(angle_degrees)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        
        # Rotation matrix
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        # Base vectors
        if base == 'image':
            base_up = np.array([0, -1])    # Up is negative Y
            base_right = np.array([1, 0])  # Right is positive X
        else:  # math
            base_up = np.array([0, 1])     # Up is positive Y
            base_right = np.array([1, 0])  # Right is positive X
        
        # Rotate
        new_up = rot @ base_up
        new_right = rot @ base_right
        
        return cls(up_vector=tuple(new_up), right_vector=tuple(new_right), **kwargs)
    
    @classmethod
    def from_reference_points(cls, head_point: Tuple[float, float], 
                              feet_point: Tuple[float, float],
                              **kwargs) -> 'CoordinateConfig':
        """
        Define coordinate system from a reference standing person.
        
        Args:
            head_point: (x, y) position of a standing person's head
            feet_point: (x, y) position of the same person's feet
        
        The up vector will point from feet to head.
        
        Example:
            # From first frame of video with person standing
            coord = CoordinateConfig.from_reference_points(
                head_point=(320, 100),   # Nose position
                feet_point=(320, 450),   # Ankle position
            )
        """
        head = np.array(head_point)
        feet = np.array(feet_point)
        
        up_vec = head - feet  # Points from feet toward head
        up_vec = up_vec / np.linalg.norm(up_vec)
        
        # Right is perpendicular (90° clockwise from up)
        right_vec = np.array([up_vec[1], -up_vec[0]])
        
        return cls(up_vector=tuple(up_vec), right_vector=tuple(right_vec), **kwargs)
    
    @classmethod
    def from_keypoints(cls, keypoints: np.ndarray, assume_standing: bool = True,
                       **kwargs) -> 'CoordinateConfig':
        """
        Auto-detect coordinate system from keypoints of a standing person.
        
        Args:
            keypoints: 17x3 COCO keypoints of a STANDING person
            assume_standing: If True, assumes person is upright
        
        Example:
            # Auto-detect from first frame
            coord = CoordinateConfig.from_keypoints(first_frame_keypoints)
        """
        nose = keypoints[0][:2]
        ankles = (keypoints[15][:2] + keypoints[16][:2]) / 2
        
        if assume_standing:
            # Up direction is from ankles to nose
            up_vec = nose - ankles
            up_vec = up_vec / np.linalg.norm(up_vec)
            right_vec = np.array([up_vec[1], -up_vec[0]])
            
            return cls(up_vector=tuple(up_vec), right_vector=tuple(right_vec), **kwargs)
        else:
            raise ValueError("Cannot auto-detect from non-standing pose")
    
    # ==================== COMPARISON METHODS ====================
    
    def is_above(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """
        Check if point1 is PHYSICALLY ABOVE point2.
        Uses the defined up_vector to determine "above".
        """
        p1 = np.array(point1[:2])
        p2 = np.array(point2[:2])
        diff = p1 - p2  # Vector from p2 to p1
        
        # Project onto up direction
        projection = np.dot(diff, self._up)
        return projection > 0  # Positive projection = p1 is higher
    
    def is_above_y(self, y1: float, y2: float) -> bool:
        """Shorthand for checking Y values only (assumes standard axes)."""
        # Use up vector's Y component to determine direction
        if self._up[1] < 0:  # Up is negative Y (image coords)
            return y1 < y2
        else:  # Up is positive Y (math coords)
            return y1 > y2
    
    def is_below(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """Check if point1 is PHYSICALLY BELOW point2."""
        return self.is_above(point2, point1)
    
    def is_left_of(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """Check if point1 is to the LEFT of point2."""
        p1 = np.array(point1[:2])
        p2 = np.array(point2[:2])
        diff = p1 - p2
        projection = np.dot(diff, self._left)
        return projection > 0
    
    def is_right_of(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> bool:
        """Check if point1 is to the RIGHT of point2."""
        return self.is_left_of(point2, point1)
    
    # ==================== MEASUREMENT METHODS ====================
    
    def vertical_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Get vertical distance between two points (along up axis)."""
        p1 = np.array(point1[:2])
        p2 = np.array(point2[:2])
        diff = p1 - p2
        return abs(np.dot(diff, self._up))
    
    def horizontal_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Get horizontal distance between two points (along right axis)."""
        p1 = np.array(point1[:2])
        p2 = np.array(point2[:2])
        diff = p1 - p2
        return abs(np.dot(diff, self._right))
    
    def height_above(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """
        Get signed height of point1 above point2.
        Positive = point1 is above, Negative = point1 is below.
        """
        p1 = np.array(point1[:2])
        p2 = np.array(point2[:2])
        diff = p1 - p2
        return np.dot(diff, self._up)
    
    def upward_velocity(self, old_pos: Tuple[float, float], new_pos: Tuple[float, float]) -> float:
        """
        Calculate upward velocity (positive = moving up).
        """
        old_p = np.array(old_pos[:2])
        new_p = np.array(new_pos[:2])
        displacement = new_p - old_p
        return np.dot(displacement, self._up)
    
    def downward_velocity(self, old_pos: Tuple[float, float], new_pos: Tuple[float, float]) -> float:
        """Calculate downward velocity (positive = moving down)."""
        return -self.upward_velocity(old_pos, new_pos)
    
    # ==================== ANGLE CALCULATIONS ====================
    
    def angle_from_up(self, vector: Tuple[float, float]) -> float:
        """
        Calculate angle of a vector from the UP direction.
        
        Returns:
            Angle in degrees (0° = pointing up, 90° = horizontal, 180° = pointing down)
        """
        vec = np.array(vector[:2])
        if np.linalg.norm(vec) < 1e-6:
            return 0.0
        
        vec_norm = vec / np.linalg.norm(vec)
        dot = np.clip(np.dot(vec_norm, self._up), -1, 1)
        return np.degrees(np.arccos(dot))
    
    def angle_from_down(self, vector: Tuple[float, float]) -> float:
        """Calculate angle from DOWN direction."""
        return 180 - self.angle_from_up(vector)
    
    def angle_from_right(self, vector: Tuple[float, float]) -> float:
        """Calculate angle from RIGHT direction."""
        vec = np.array(vector[:2])
        if np.linalg.norm(vec) < 1e-6:
            return 0.0
        
        vec_norm = vec / np.linalg.norm(vec)
        dot = np.clip(np.dot(vec_norm, self._right), -1, 1)
        return np.degrees(np.arccos(dot))
    
    # ==================== SPINE CALCULATIONS ====================
    
    def spine_vector(self, shoulders: np.ndarray, hips: np.ndarray) -> np.ndarray:
        """Get spine vector pointing from hips to shoulders."""
        return np.array(shoulders[:2]) - np.array(hips[:2])
    
    def spine_angle(self, shoulders: np.ndarray, hips: np.ndarray) -> float:
        """
        Calculate spine angle from vertical (up direction).
        
        Returns:
            0° = perfectly upright (spine aligned with up)
            90° = horizontal (lying down)
        """
        spine = self.spine_vector(shoulders, hips)
        return self.angle_from_up(spine)
    
    def is_upright(self, shoulders: np.ndarray, hips: np.ndarray, threshold: float = 30.0) -> bool:
        """Check if spine is upright (within threshold degrees of vertical)."""
        return self.spine_angle(shoulders, hips) < threshold
    
    def is_horizontal(self, shoulders: np.ndarray, hips: np.ndarray, threshold: float = 60.0) -> bool:
        """Check if spine is horizontal (more than threshold degrees from vertical)."""
        return self.spine_angle(shoulders, hips) > threshold
    
    # ==================== BODY ANALYSIS ====================
    
    def body_vertical_extent(self, keypoints: np.ndarray) -> float:
        """
        Calculate the vertical extent (height) of a person in the frame.
        """
        nose = keypoints[0][:2]
        ankles = (keypoints[15][:2] + keypoints[16][:2]) / 2
        return self.vertical_distance(nose, ankles)
    
    def body_horizontal_extent(self, keypoints: np.ndarray) -> float:
        """
        Calculate the horizontal extent (width) of a person in the frame.
        """
        # Find leftmost and rightmost points
        valid_points = [kp[:2] for kp in keypoints if kp[2] > 0.3]
        if not valid_points:
            return 0.0
        
        projections = [np.dot(p, self._right) for p in valid_points]
        return max(projections) - min(projections)
    
    def is_body_upright(self, keypoints: np.ndarray) -> bool:
        """
        Check if body is in upright configuration (standing/sitting).
        Checks that head is above torso is above legs.
        """
        try:
            nose = keypoints[0][:2]
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2
            ankles = (keypoints[15][:2] + keypoints[16][:2]) / 2
            
            return (self.is_above(nose, shoulders) and
                    self.is_above(shoulders, hips) and
                    self.is_above(hips, ankles))
        except:
            return False
    
    def is_body_horizontal(self, keypoints: np.ndarray, tolerance: float = 50.0) -> bool:
        """
        Check if body is lying horizontally (all parts at similar vertical level).
        """
        try:
            points = [
                keypoints[0][:2],  # nose
                (keypoints[5][:2] + keypoints[6][:2]) / 2,  # shoulders
                (keypoints[11][:2] + keypoints[12][:2]) / 2,  # hips
                (keypoints[15][:2] + keypoints[16][:2]) / 2,  # ankles
            ]
            
            # Project all points onto up axis
            heights = [np.dot(p, self._up) for p in points]
            return (max(heights) - min(heights)) < tolerance
        except:
            return False
    
    # ==================== INFO / DEBUG ====================
    
    def describe(self) -> str:
        """Get human-readable description."""
        lines = [
            "=" * 60,
            "COORDINATE SYSTEM CONFIGURATION",
            "=" * 60,
            f"Up vector:    {tuple(self._up.round(3))}",
            f"Right vector: {tuple(self._right.round(3))}",
            f"Origin:       {self.origin}",
            "",
            "INTERPRETATION:",
            f"  'Above' means: in direction of {tuple(self._up.round(2))}",
            f"  'Below' means: in direction of {tuple(self._down.round(2))}",
            f"  'Right' means: in direction of {tuple(self._right.round(2))}",
            f"  'Left' means:  in direction of {tuple(self._left.round(2))}",
            "",
        ]
        
        # Interpret for user
        if np.allclose(self._up, [0, -1], atol=0.1):
            lines.append("This is STANDARD IMAGE coordinates (Y increases downward)")
        elif np.allclose(self._up, [0, 1], atol=0.1):
            lines.append("This is MATHEMATICAL coordinates (Y increases upward)")
        else:
            angle = np.degrees(np.arctan2(self._up[0], -self._up[1]))
            lines.append(f"This is ROTATED {angle:.1f}° from standard image coordinates")
        
        lines.append("=" * 60)
        return "\n".join(lines)
    
    def validate_keypoints(self, keypoints: np.ndarray) -> dict:
        """Validate and analyze keypoints."""
        result = {
            'valid': True,
            'issues': [],
            'analysis': {}
        }
        
        try:
            nose = keypoints[0][:2]
            shoulders = (keypoints[5][:2] + keypoints[6][:2]) / 2
            hips = (keypoints[11][:2] + keypoints[12][:2]) / 2
            ankles = (keypoints[15][:2] + keypoints[16][:2]) / 2
            
            # Heights (projected onto up axis)
            result['analysis']['nose_height'] = float(np.dot(nose, self._up))
            result['analysis']['shoulder_height'] = float(np.dot(shoulders, self._up))
            result['analysis']['hip_height'] = float(np.dot(hips, self._up))
            result['analysis']['ankle_height'] = float(np.dot(ankles, self._up))
            
            # Spine
            result['analysis']['spine_angle'] = self.spine_angle(shoulders, hips)
            
            # Posture
            if self.is_body_upright(keypoints):
                result['analysis']['posture'] = 'UPRIGHT'
            elif self.is_body_horizontal(keypoints):
                result['analysis']['posture'] = 'HORIZONTAL (lying)'
            else:
                result['analysis']['posture'] = 'BENT/CROUCHING'
                
        except Exception as e:
            result['valid'] = False
            result['issues'].append(str(e))
        
        return result


# ==================== PRESET CONFIGURATIONS ====================

def get_coordinator(preset: str = 'image', **kwargs) -> CoordinateConfig:
    """
    Get a preset coordinate configuration.
    
    Presets:
        'image': Standard image/video (Y down, origin top-left)
        'math': Mathematical (Y up, origin bottom-left)
        'opencv': Same as image
        'yolo': Same as image
    """
    presets = {
        'image': {'up_vector': (0, -1), 'right_vector': (1, 0), 'origin': 'top_left'},
        'math': {'up_vector': (0, 1), 'right_vector': (1, 0), 'origin': 'bottom_left'},
        'opencv': {'up_vector': (0, -1), 'right_vector': (1, 0), 'origin': 'top_left'},
        'yolo': {'up_vector': (0, -1), 'right_vector': (1, 0), 'origin': 'top_left'},
    }
    
    if preset not in presets:
        print(f"Unknown preset '{preset}', using 'image'")
        preset = 'image'
    
    config = presets[preset].copy()
    config.update(kwargs)
    
    return CoordinateConfig(**config)


# ==================== 3D COORDINATE CONFIG ====================

@dataclass
class Coordinate3DConfig:
    """
    Full 3D coordinate system configuration.
    
    Defines X, Y, Z axis vectors with rotation angles.
    Created by the visual 3D coordinate editor.
    """
    x_vector: Tuple[float, float, float] = (1.0, 0.0, 0.0)    # Right
    y_vector: Tuple[float, float, float] = (0.0, 1.0, 0.0)    # Down (image coords)
    z_vector: Tuple[float, float, float] = (0.0, 0.0, 1.0)    # Toward camera
    
    rotation_x: float = 0.0  # Pitch
    rotation_y: float = 0.0  # Yaw
    rotation_z: float = 0.0  # Roll
    
    # Cached numpy arrays
    _x: np.ndarray = field(default=None, repr=False)
    _y: np.ndarray = field(default=None, repr=False)
    _z: np.ndarray = field(default=None, repr=False)
    
    def __post_init__(self):
        """Initialize numpy arrays."""
        self._x = np.array(self.x_vector, dtype=float)
        self._y = np.array(self.y_vector, dtype=float)
        self._z = np.array(self.z_vector, dtype=float)
    
    @property
    def up_vector(self) -> np.ndarray:
        """Get the up direction (negative Y in standard image coords)."""
        return -self._y
    
    @property
    def down_vector(self) -> np.ndarray:
        """Get the down direction."""
        return self._y
    
    @property 
    def right_vector(self) -> np.ndarray:
        """Get the right direction."""
        return self._x
    
    @property
    def forward_vector(self) -> np.ndarray:
        """Get the forward direction (toward camera)."""
        return self._z
    
    def to_2d_config(self) -> CoordinateConfig:
        """Convert to 2D CoordinateConfig for compatibility."""
        # Project 3D vectors to 2D (XY plane)
        up_2d = (-self._y[0], -self._y[1])  # Negative Y is up
        right_2d = (self._x[0], self._x[1])
        
        return CoordinateConfig(
            up_vector=up_2d,
            right_vector=right_2d,
            forward_vector=tuple(self._z),
        )
    
    def transform_point(self, point_3d: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Transform a point from world coordinates to this coordinate system."""
        p = np.array(point_3d)
        # Transform using axis vectors as basis
        return (
            float(np.dot(p, self._x)),
            float(np.dot(p, self._y)),
            float(np.dot(p, self._z)),
        )


# ==================== GLOBAL DEFAULT ====================

_default_coordinator: Optional[CoordinateConfig] = None
_default_3d_coordinator: Optional[Coordinate3DConfig] = None


def set_default_coordinator(coord: CoordinateConfig):
    """Set the global default 2D coordinator."""
    global _default_coordinator
    _default_coordinator = coord


def set_default_3d_coordinator(coord: Coordinate3DConfig):
    """Set the global default 3D coordinator."""
    global _default_3d_coordinator
    _default_3d_coordinator = coord
    # Also update 2D coordinator for compatibility
    set_default_coordinator(coord.to_2d_config())


def get_default_coordinator() -> CoordinateConfig:
    """Get the global default 2D coordinator (creates one if needed)."""
    global _default_coordinator
    if _default_coordinator is None:
        _default_coordinator = get_coordinator('image')
    return _default_coordinator


def get_default_3d_coordinator() -> Optional[Coordinate3DConfig]:
    """Get the global default 3D coordinator (may be None if not set)."""
    return _default_3d_coordinator

