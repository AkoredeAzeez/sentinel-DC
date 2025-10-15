# Pose Pipeline Integration

This document explains how the multi-threaded pose pipeline integrates with the existing behavioral detection system.

## Quick start

1. Ensure you have the pose model (e.g., `yolo11n-pose.pt`) available and update `config.yaml`.
2. Run the pose-enabled main script:

```powershell
python main_updated.py
```

## Files added
- `pose_pipeline/pose_worker.py` - background pose inference worker
- `pose_pipeline/pose_utils.py` - transformations and skeleton drawing
- `pose_pipeline/gait_analyzer.py` - simple gait/stance heuristics
- `detectors/pose_detector.py` - integrates pose analysis into BehaviorManager
- `main_updated.py` - example main with pose integration

## Configuration
- `config.yaml` now includes a `pose:` section. Toggle with `pose.enable`.

## Notes
- The worker uses Ultralytics YOLO for pose inference; ensure `ultralytics` and `torch` are installed.
- The pose worker loads the model in a background thread — initial start may take time.
- For production, tune `queue_max_size`, `max_results_age`, and thresholds in `config.yaml`.

## Troubleshooting
- If pose worker fails to start, check model path and GPU availability.
- If no keypoints appear, verify `pose.enable` is true and the model file supports keypoints.

