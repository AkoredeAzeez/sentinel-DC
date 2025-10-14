pose_pipeline/README.md

Overview
--------
This folder contains a small, self-contained pose analysis pipeline used by the
BehavioralDetector project to extract pose keypoints from person crops and
perform higher-level gait/pose analysis.

Components
----------
- pose_worker.py
  - Background worker that loads an Ultralytics YOLO pose model (COCO-format
    keypoints) and performs inference on person crops fed via a `Queue`.
  - Writes results to a shared `results_map` protected by a `threading.Lock`.

- pose_utils.py
  - Utilities for transforming crop-relative keypoints back to frame
    coordinates and for drawing skeletons on frames.

- gait_analyzer.py
  - AdvancedGaitAnalyzer: multi-frame gait pattern detection, single-frame
    pose scoring (aggressive stance, arms raised, crouch), and basic
    group-formation heuristics.

Quick usage (from `main.py`)
----------------------------
The canonical `main.py` integrates the pipeline like this:

- Create a `pose_queue = Queue(maxsize=cfg['pose']['queue_max_size'])`.
- Create `pose_results_map = {}` and `pose_lock = threading.Lock()`.
- Start the worker:

    pose_worker = PoseWorker(model_path, pose_queue, pose_results_map, pose_lock, stop_event, cfg.get('pose', {}))
    pose_worker.start()

- For each tracked person, enqueue a crop:

    pose_queue.put_nowait({'track_id': tid, 'crop': crop, 'bbox': [x, y, w, h], 'timestamp': time.time()})

- After a short delay (worker needs time to run), read results under `pose_lock`:

    with pose_lock:
        entry = pose_results_map.get(tid)
        # entry contains fields: keypoints (np.array), confidence, timestamp, bbox

Configuration keys (config.yaml: `pose:` section)
--------------------------------------------------
- enable: bool (default false) - enable the pose pipeline
- model_path: str - path to your pose model (Ultralytics format)
- device: str (optional) - device string for Ultralytics (e.g., 'cpu', '0')
- queue_max_size: int - queue size for crops
- queue_timeout: float - worker queue timeout (seconds)
- max_results_age: float - TTL for results in seconds
- confidence_threshold: float - model confidence threshold
- min_keypoint_confidence: float - visualization threshold for drawing skeletons
- history_length: int - frames to keep for gait analysis
- gait_anomaly_threshold: float - threshold for gait anomaly events
- pose_threat_threshold: float - threshold for single-frame pose threats

Troubleshooting
---------------
- Model not found / weight errors:
  - Set `POSE_MODEL_PATH` env var or update `pose.model_path` in `config.yaml`.
  - Ensure model file is compatible with Ultralytics YOLO pose API.

- Worker starts but no results:
  - Ensure crops contain persons (not empty or out-of-bounds crops).
  - Increase `queue_max_size` and check that `pose_queue.put_nowait` isn't
    raising `Queue.Full` repeatedly.

- Slow throughput / expensive GPU ops:
  - Use a smaller pose model for real-time workloads.
  - Pin the pose worker to a GPU device by setting `device` in the config,
    or set `CUDA_VISIBLE_DEVICES` before running.

Smoke test (quick sanity)
------------------------
A small smoke test is available in `pose_pipeline/gait_analyzer.py` (run
`python -c "from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer; print('OK')"`)
which validates imports and basic object creation.

Notes
-----
This pipeline is intentionally minimal: it focuses on stable, explainable
heuristics rather than deep, opaque models. Thresholds should be tuned to
your camera geometry and scene (distance, FOV, resolution). If you want, I
can add a small CLI test that runs the pose worker on a sample image and
prints the keypoints for immediate local verification.
