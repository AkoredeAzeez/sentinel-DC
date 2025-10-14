"""
Main script with optional multi-threaded pose estimation integration.
# NEW: Adds pose pipeline integration while preserving original behavior.
"""
import os
import time
import cv2
import threading
import queue
import numpy as np
from ultralytics import YOLO
from behavior_manager import BehaviorManager
try:
    # Prefer to reuse initialization helper if available in main.py
    from main import initialize_behavior_manager
except Exception:
    initialize_behavior_manager = None
from utils import load_config, generate_alert_message, ask_for_doors, ask_for_security_level

# NEW: pose pipeline imports
from pose_pipeline.pose_worker import PoseWorker
from pose_pipeline.pose_utils import transform_keypoints, draw_skeleton


def main():
    cfg = load_config()

    has_doors = ask_for_doors()
    security_mode, behavior_cfg = ask_for_security_level()
    if security_mode is None or behavior_cfg is None:
        print("Failed to load behavior configuration. Exiting.")
        return

    cap = cv2.VideoCapture(cfg['input'])
    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    fps = cfg.get('frame_rate_override', 0) or cap.get(cv2.CAP_PROP_FPS) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    model = YOLO(cfg['yolo_weights'])
    if initialize_behavior_manager is not None:
        bm = initialize_behavior_manager(behavior_cfg, fps, has_doors, None, frame_width, frame_height, security_mode)
    else:
        bm = BehaviorManager(behavior_cfg, fps, mode='assume_first_authorized', frame_width=frame_width, frame_height=frame_height)

    # NEW: Pose pipeline setup
    enable_pose = cfg.get('pose', {}).get('enable', True)
    pose_queue = queue.Queue(maxsize=cfg.get('pose', {}).get('queue_max_size', 50))
    pose_results_map = {}
    pose_lock = threading.Lock()
    pose_stop_event = threading.Event()
    pose_worker = None
    if enable_pose:
        pose_model_path = os.getenv('POSE_MODEL_PATH', cfg.get('pose', {}).get('model_path', 'yolo11n-pose.pt'))
        pose_worker = PoseWorker(pose_model_path, pose_queue, pose_results_map, pose_lock, pose_stop_event, cfg.get('pose', {}))
        pose_worker.start()
        print(f"PoseWorker started with {pose_model_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True, tracker=cfg.get('tracker_config', 'tracker_configs/botsort_stable_ids.yaml'), classes=[0])[0]

            tracked = []
            if results.boxes is not None:
                boxes = results.boxes.xyxy.cpu().numpy().astype(int)
                ids = results.boxes.id.cpu().numpy().astype(int) if results.boxes.id is not None else []
                for (x1, y1, x2, y2), tid in zip(boxes, ids):
                    tracked.append({'track_id': int(tid), 'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)]})
                    # NEW: enqueue crop
                    if enable_pose and pose_worker is not None:
                        x, y, w, h = tracked[-1]['bbox']
                        crop = frame[y:y+h, x:x+w].copy()
                        try:
                            pose_queue.put_nowait({'track_id': int(tid), 'crop': crop, 'bbox': tracked[-1]['bbox'], 'timestamp': time.time()})
                        except queue.Full:
                            pass

            # NEW: attach pose results to tracked objects
            if enable_pose:
                with pose_lock:
                    for obj in tracked:
                        tid = obj['track_id']
                        if tid in pose_results_map:
                            entry = pose_results_map[tid]
                            kpts = entry.get('keypoints')
                            if kpts is not None:
                                # kpts are crop-relative; transform to frame coords
                                bbox = obj['bbox']
                                tbbox = (bbox[0], bbox[1], bbox[2], bbox[3])
                                try:
                                    frame_kpts = transform_keypoints(kpts, tbbox)
                                    obj['pose_keypoints'] = frame_kpts
                                    obj['pose_confidence'] = entry.get('confidence', 1.0)
                                except Exception:
                                    pass

            # Pass to behavior manager
            events = bm.analyze(tracked)

            # Visualization: draw skeletons
            if enable_pose:
                for obj in tracked:
                    if 'pose_keypoints' in obj:
                        try:
                            frame = draw_skeleton(frame, obj['pose_keypoints'], confs=None, conf_thresh=cfg.get('pose', {}).get('min_keypoint_confidence', 0.3))
                        except Exception:
                            pass

            cv2.imshow('Pose-Enabled', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pose_stop_event.set()
        if pose_worker is not None:
            pose_worker.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
