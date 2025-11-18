# Depth Estimation and Scale Normalization

This implementation adds depth estimation and distance-invariant features to the behavioral detection system, making it robust to varying camera angles and distances.

## Features Added

### 1. Depth Estimation (`depth_utils.py`)
- **Geometric depth estimation** using known object heights and camera intrinsics
- **Pose-based depth estimation** using skeleton keypoints for more accuracy
- **Camera calibration** with configurable focal length and principal point
- **Scale normalization** to convert pixel measurements to real-world units

### 2. Distance-Invariant Features
- **Real-world velocities** (m/s instead of pixels/frame)
- **Real-world positions** (meters instead of pixels)
- **Normalized speeds** independent of camera distance
- **Scale-corrected spatial features**

### 3. Updated Detectors

#### Clustering Detector
- **Distance-invariant clustering**: Features normalized to real-world units
- **Dual mode**: Can use pixel-based (legacy) or distance-invariant features
- **Enhanced metadata**: Includes depth information and normalization status

#### Loitering Detector
- **Real-world distance thresholds**: Meters instead of pixels
- **Depth-aware spatial analysis**: Accounts for varying distances
- **Dual thresholds**: Pixel and meter-based thresholds supported

#### Sudden Movement Detector
- **Real-world velocity calculations**: Meters/second velocities
- **Distance-normalized speed detection**: Independent of camera zoom/distance
- **Enhanced sensitivity**: More accurate movement pattern detection

## Configuration

Add to `config.yaml`:

```yaml
depth:
  enabled: true
  camera:
    focal_length: 800  # pixels (approximate for 60 degree FOV)
    sensor_width: 0
    sensor_height: 0
    principal_point: [640, 360]  # center of frame
  known_heights:
    person: 1.7
    car: 1.5
    bicycle: 1.2
    motorcycle: 1.0
    truck: 3.0
    bus: 3.5

loiter:
  use_real_world_distances: true
  min_spatial_threshold_m: 2.0
  max_spatial_threshold_m: 5.0

sudden_movement:
  use_real_world_velocities: true
  stationary_threshold_mps: 0.5

clustering:
  use_distance_invariant: true
```

## Benefits

1. **Camera-angle invariance**: Same behaviors detected regardless of camera viewpoint
2. **Distance robustness**: Performance consistent across different object distances
3. **Real-world metrics**: Thresholds and alerts use meaningful units (meters, m/s)
4. **Enhanced accuracy**: More precise behavioral pattern detection
5. **Backward compatibility**: Legacy pixel-based mode still available

## Technical Details

### Depth Estimation Methods
- **Bounding box**: Uses object height in pixels vs known real height
- **Pose keypoints**: Uses torso measurements for better accuracy
- **Confidence scoring**: Based on keypoint availability and bbox size

### Scale Normalization
- **Position**: Pixel coordinates → real-world meters relative to camera
- **Velocity**: Pixel/frame changes → meters/second
- **Area**: Pixel area → square meters

### Feature Engineering
- **11-dimensional feature vectors** for clustering (vs 10 in pixel mode)
- **Depth confidence** included as feature for quality assessment
- **Standardized scaling** across all distance ranges

## Usage

The system automatically uses depth estimation when `depth.enabled: true`. Individual detectors can opt into distance-invariant features via their configuration flags:

- `clustering.use_distance_invariant`
- `loiter.use_real_world_distances`
- `sudden_movement.use_real_world_velocities`

All detectors maintain backward compatibility and can fall back to pixel-based calculations if depth estimation fails.