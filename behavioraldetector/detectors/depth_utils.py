"""
Depth Estimation and Scale Normalization Utilities
Provides distance-invariant feature extraction for behavioral detectors
"""

import numpy as np
import math
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum


class DepthMethod(Enum):
    """Depth estimation methods"""
    GEOMETRIC = "geometric"  # Using known object heights and camera intrinsics
    SIZE_BASED = "size_based"  # Using relative object sizes
    STEREO = "stereo"  # Stereo vision (future)
    MONOCULAR = "monocular"  # Deep learning monocular depth (future)


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters"""
    focal_length: float  # in pixels
    sensor_width: float  # in mm (optional, for more accurate calculations)
    sensor_height: float  # in mm (optional)
    principal_point: Tuple[float, float] = (0, 0)  # cx, cy in pixels

    @classmethod
    def from_fov(cls, fov_degrees: float, image_width: int, image_height: int) -> 'CameraIntrinsics':
        """Create intrinsics from field of view"""
        fov_rad = math.radians(fov_degrees)
        focal_length = image_width / (2 * math.tan(fov_rad / 2))
        return cls(
            focal_length=focal_length,
            sensor_width=0,
            sensor_height=0,
            principal_point=(image_width / 2, image_height / 2)
        )


@dataclass
class DepthEstimate:
    """Depth estimation result"""
    distance: float  # in meters
    confidence: float  # 0-1
    method: DepthMethod


class DepthEstimator:
    """Depth estimation using geometric methods"""

    def __init__(self, camera_intrinsics: CameraIntrinsics,
                 known_heights: Dict[str, float] = None):
        """
        Initialize depth estimator

        Args:
            camera_intrinsics: Camera calibration parameters
            known_heights: Dictionary of object class names to real-world heights in meters
        """
        self.camera = camera_intrinsics
        self.known_heights = known_heights or {
            'person': 1.7,  # Average adult height
            'car': 1.5,     # Average car height
            'bicycle': 1.2, # Average bicycle height
            'motorcycle': 1.0,
            'truck': 3.0,
            'bus': 3.5
        }

    def estimate_depth_from_bbox(self, bbox: Tuple[float, float, float, float],
                               object_class: str = 'person',
                               real_height: Optional[float] = None) -> DepthEstimate:
        """
        Estimate depth using bounding box height and known real-world height

        Args:
            bbox: (x1, y1, x2, y2) bounding box
            object_class: Object class name
            real_height: Override real-world height in meters

        Returns:
            DepthEstimate object
        """
        x1, y1, x2, y2 = bbox
        bbox_height = y2 - y1

        if bbox_height <= 0:
            return DepthEstimate(distance=10.0, confidence=0.0, method=DepthMethod.GEOMETRIC)

        # Use provided height or lookup from known heights
        height_m = real_height or self.known_heights.get(object_class, 1.7)

        # Geometric depth estimation: distance = (focal_length * real_height) / bbox_height
        distance = (self.camera.focal_length * height_m) / bbox_height

        # Confidence based on bbox size (larger = more confident)
        confidence = min(1.0, bbox_height / 100.0)

        return DepthEstimate(distance=distance, confidence=confidence, method=DepthMethod.GEOMETRIC)

    def estimate_depth_from_pose(self, keypoints: np.ndarray,
                               object_class: str = 'person') -> DepthEstimate:
        """
        Estimate depth using pose keypoints (more accurate than bbox)

        Args:
            keypoints: Pose keypoints array (17, 3) for COCO format
            object_class: Object class name

        Returns:
            DepthEstimate object
        """
        if keypoints.shape[0] < 17:
            # Fallback to bbox method if pose not available
            return DepthEstimate(distance=5.0, confidence=0.3, method=DepthMethod.GEOMETRIC)

        # Use shoulder-to-hip distance as reference
        # COCO keypoints: 5=left_shoulder, 6=right_shoulder, 11=left_hip, 12=right_hip
        shoulder_left = keypoints[5][:2] if keypoints[5][2] > 0.5 else None
        shoulder_right = keypoints[6][:2] if keypoints[6][2] > 0.5 else None
        hip_left = keypoints[11][:2] if keypoints[11][2] > 0.5 else None
        hip_right = keypoints[12][:2] if keypoints[12][2] > 0.5 else None

        # Calculate torso height in pixels
        torso_pixels = 0
        count = 0

        if shoulder_left is not None and hip_left is not None:
            torso_pixels += abs(shoulder_left[1] - hip_left[1])
            count += 1
        if shoulder_right is not None and hip_right is not None:
            torso_pixels += abs(shoulder_right[1] - hip_right[1])
            count += 1

        if count == 0 or torso_pixels <= 0:
            return DepthEstimate(distance=5.0, confidence=0.2, method=DepthMethod.GEOMETRIC)

        torso_pixels /= count

        # Average torso height for adult is ~0.8m (shoulders to hips)
        real_torso_height = 0.8
        distance = (self.camera.focal_length * real_torso_height) / torso_pixels

        confidence = min(1.0, count / 2.0 * 0.8)  # Higher confidence with more keypoints

        return DepthEstimate(distance=distance, confidence=confidence, method=DepthMethod.GEOMETRIC)


class ScaleNormalizer:
    """Normalize measurements to real-world units using depth estimates"""

    def __init__(self, depth_estimator: DepthEstimator):
        self.depth_estimator = depth_estimator

    def normalize_position(self, pixel_position: Tuple[float, float],
                         depth: DepthEstimate) -> Tuple[float, float]:
        """
        Convert pixel position to real-world coordinates (relative to camera)

        Args:
            pixel_position: (x, y) in pixels
            depth: Depth estimate

        Returns:
            (x, y) in meters relative to camera center
        """
        px, py = pixel_position
        cx, cy = self.depth_estimator.camera.principal_point

        # Convert pixel offsets to angles, then to real-world distances
        pixel_to_angle = 1.0 / self.depth_estimator.camera.focal_length

        angle_x = (px - cx) * pixel_to_angle
        angle_y = (py - cy) * pixel_to_angle

        # Real-world position at given depth
        x_world = depth.distance * math.tan(angle_x)
        y_world = depth.distance * math.tan(angle_y)

        return x_world, y_world

    def normalize_velocity(self, pixel_velocity: Tuple[float, float],
                          depth: DepthEstimate, time_delta: float) -> Tuple[float, float]:
        """
        Convert pixel/frame velocity to real-world m/s

        Args:
            pixel_velocity: (vx, vy) in pixels/frame
            depth: Depth estimate
            time_delta: Time between frames in seconds

        Returns:
            (vx, vy) in m/s
        """
        if time_delta <= 0:
            return 0.0, 0.0

        vx_px, vy_px = pixel_velocity

        # Convert pixel movement to angular movement, then to real-world velocity
        pixel_to_angle = 1.0 / self.depth_estimator.camera.focal_length

        # Angular velocity (radians per second)
        omega_x = (vx_px * pixel_to_angle) / time_delta
        omega_y = (vy_px * pixel_to_angle) / time_delta

        # Real-world velocity at given depth
        vx_world = omega_x * depth.distance
        vy_world = omega_y * depth.distance

        return vx_world, vy_world

    def normalize_speed(self, pixel_speed: float, depth: DepthEstimate,
                       time_delta: float) -> float:
        """
        Convert pixel/frame speed to real-world m/s

        Args:
            pixel_speed: Speed in pixels/frame
            depth: Depth estimate
            time_delta: Time between frames in seconds

        Returns:
            Speed in m/s
        """
        if time_delta <= 0:
            return 0.0

        # Convert to angular speed, then real-world speed
        pixel_to_angle = 1.0 / self.depth_estimator.camera.focal_length
        angular_speed = (pixel_speed * pixel_to_angle) / time_delta

        return angular_speed * depth.distance

    def normalize_area(self, pixel_area: float, depth: DepthEstimate) -> float:
        """
        Convert pixel area to real-world area in m²

        Args:
            pixel_area: Area in pixels²
            depth: Depth estimate

        Returns:
            Area in m²
        """
        # Area scales with square of distance
        pixel_to_meter = depth.distance / self.depth_estimator.camera.focal_length
        return pixel_area * (pixel_to_meter ** 2)


class DistanceInvariantFeatures:
    """Extract distance-invariant behavioral features"""

    def __init__(self, depth_estimator: DepthEstimator, scale_normalizer: ScaleNormalizer):
        self.depth_estimator = depth_estimator
        self.scale_normalizer = scale_normalizer

    def extract_features(self, track_history: List[Tuple[float, float, float]],
                        bbox_history: List[Tuple[float, float, float, float]],
                        pose_history: Optional[List[np.ndarray]] = None,
                        object_class: str = 'person') -> Optional[np.ndarray]:
        """
        Extract distance-invariant behavioral features

        Args:
            track_history: List of (x, y, timestamp) pixel positions
            bbox_history: List of (x1, y1, x2, y2) bounding boxes
            pose_history: Optional list of pose keypoints
            object_class: Object class for depth estimation

        Returns:
            Feature vector or None if insufficient data
        """
        if len(track_history) < 3 or len(bbox_history) < 3:
            return None

        # Estimate depth (use most recent bbox)
        latest_bbox = bbox_history[-1]
        depth_est = self.depth_estimator.estimate_depth_from_bbox(latest_bbox, object_class)

        # If pose available, use more accurate depth estimation
        if pose_history and len(pose_history) > 0:
            latest_pose = pose_history[-1]
            depth_est = self.depth_estimator.estimate_depth_from_pose(latest_pose, object_class)

        # Normalize positions to real-world coordinates
        world_positions = []
        for pos in track_history:
            px, py, ts = pos
            wx, wy = self.scale_normalizer.normalize_position((px, py), depth_est)
            world_positions.append((wx, wy, ts))

        # Calculate real-world velocities and speeds
        velocities = []
        speeds = []
        directions = []

        for i in range(1, len(world_positions)):
            x1, y1, t1 = world_positions[i-1]
            x2, y2, t2 = world_positions[i]

            dt = t2 - t1
            if dt <= 0:
                continue

            vx = (x2 - x1) / dt
            vy = (y2 - y1) / dt
            speed = math.sqrt(vx**2 + vy**2)

            velocities.append((vx, vy))
            speeds.append(speed)
            directions.append(math.atan2(vy, vx))

        if not velocities:
            return None

        # Direction change features
        direction_changes = []
        for i in range(1, len(directions)):
            change = abs(directions[i] - directions[i-1])
            direction_changes.append(min(change, 2 * math.pi - change))

        # Statistical features
        vel_array = np.array(velocities)
        avg_velocity = np.mean(vel_array, axis=0)
        avg_speed = np.mean(speeds)
        max_speed = np.max(speeds)
        speed_variance = np.var(speeds)

        avg_direction_change = np.mean(direction_changes) if direction_changes else 0
        max_direction_change = np.max(direction_changes) if direction_changes else 0

        # Spatial features (normalized to real-world)
        world_pos_array = np.array([(x, y) for x, y, _ in world_positions])
        spread_x = np.max(world_pos_array[:, 0]) - np.min(world_pos_array[:, 0])
        spread_y = np.max(world_pos_array[:, 1]) - np.min(world_pos_array[:, 1])
        area_covered = spread_x * spread_y

        # Include depth information as features
        depth_confidence = depth_est.confidence

        # Combine all features
        feature_vector = np.array([
            avg_velocity[0], avg_velocity[1],  # normalized velocity components
            avg_speed, max_speed, speed_variance,  # normalized speed features
            avg_direction_change, max_direction_change,  # direction features
            spread_x, spread_y, area_covered,  # normalized spatial features
            depth_est.distance, depth_confidence  # depth information
        ])

        return feature_vector
