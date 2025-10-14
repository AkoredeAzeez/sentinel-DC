"""
Pose worker that runs in a background thread and performs pose estimation on person crops.
"""
from typing import Dict, Any
import threading
import queue
import time
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


class PoseWorker:
    """Worker that consumes crops from a queue and updates a results map.

    Args:
        model_path: path to pose model
        in_queue: queue.Queue instance that receives dicts: {'track_id', 'crop', 'bbox', 'timestamp'}
        results_map: shared dict to write results
        lock: threading.Lock protecting results_map
        stop_event: threading.Event to signal shutdown
        cfg: config dict (keys: conf, max_age)
    """
    def __init__(self, model_path: str, in_queue: queue.Queue, results_map: Dict[int, Any], lock: threading.Lock,
                 stop_event: threading.Event, cfg: Dict[str, Any] = None):
        self.model_path = model_path
        self.in_queue = in_queue
        self.results_map = results_map
        self.lock = lock
        self.stop_event = stop_event
        self.cfg = cfg or {}
        self.conf = self.cfg.get('confidence_threshold', 0.5)
        self.queue_timeout = self.cfg.get('queue_timeout', 0.05)
        self.max_age_frames = self.cfg.get('max_results_age', 10.0)
        self._thread = None
        self._model = None
        self._fps_ts = time.time()
        self._fps_count = 0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0):
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _load_model(self):
        if YOLO is None:
            raise RuntimeError('ultralytics YOLO not available')
        self._model = YOLO(self.model_path)

    def run(self):
        try:
            self._load_model()
        except Exception as e:
            print(f"PoseWorker: failed to load model {self.model_path}: {e}")
            return

        while not self.stop_event.is_set():
            try:
                item = self.in_queue.get(timeout=self.queue_timeout)
            except queue.Empty:
                # Cleanup old results periodically
                self._cleanup_old()
                continue

            try:
                track_id = item.get('track_id')
                crop = item.get('crop')
                bbox = item.get('bbox')
                ts = item.get('timestamp', time.time())

                # Resize crop if too large to speed up pose model
                try:
                    import cv2
                    h, w = crop.shape[:2]
                    max_dim = max(h, w)
                    if max_dim > 640:
                        scale = 640 / max_dim
                        crop = cv2.resize(crop, (int(w*scale), int(h*scale)))
                except Exception:
                    pass

                results = None
                try:
                    results = self._model(crop, conf=self.conf, verbose=False)
                except Exception as e:
                    print(f"PoseWorker inference error: {e}")

                keypoints = None
                kconf = None
                if results and len(results) > 0:
                    r = results[0]
                    try:
                        # Many ultralytics versions split xy and confidence; try to get xy first
                        k_xy = None
                        k_conf = None
                        try:
                            k_xy = r.keypoints.xy.cpu().numpy()[0]
                        except Exception:
                            k_xy = None

                        # Try to get per-keypoint confidences if available
                        try:
                            # common attribute names
                            k_conf = r.keypoints.conf.cpu().numpy()[0]
                        except Exception:
                            try:
                                k_conf = r.keypoints.score.cpu().numpy()[0]
                            except Exception:
                                k_conf = None

                        if k_xy is not None:
                            # If we have xy and possibly conf, assemble (17,3)
                            if k_conf is not None and len(k_conf) == k_xy.shape[0]:
                                keypoints = np.hstack([k_xy, k_conf.reshape(-1, 1)])
                            else:
                                # No per-keypoint confs found, fall back to ones
                                keypoints = np.hstack([k_xy, np.ones((k_xy.shape[0], 1))])
                        else:
                            keypoints = None
                    except Exception:
                        try:
                            k = getattr(r, 'keypoints', None)
                            if k is not None:
                                # Ensure numpy array
                                try:
                                    keypoints = np.asarray(k)
                                except Exception:
                                    keypoints = k
                        except Exception:
                            keypoints = None

                if keypoints is not None:
                    with self.lock:
                        stored_conf = float(kconf) if kconf is not None else 1.0
                        arr_k = np.asarray(keypoints)
                        self.results_map[track_id] = {
                            'keypoints': arr_k,
                            'confidence': stored_conf,
                            'timestamp': ts,
                            'bbox': bbox
                        }
                        # Debug log: show that we wrote a pose result for this track
                        try:
                            print(f"[PoseWorker] wrote results for track={track_id}: keypoints_shape={arr_k.shape}, confidence={stored_conf:.3f}")
                        except Exception:
                            # never fail the worker for logging issues
                            pass

                # mark processed
                try:
                    self.in_queue.task_done()
                except Exception:
                    pass

                # FPS counter
                self._fps_count += 1
                now = time.time()
                if now - self._fps_ts >= 1.0:
                    fps = self._fps_count / (now - self._fps_ts)
                    self._fps_ts = now
                    self._fps_count = 0
                    # print(f"PoseWorker FPS: {fps:.1f}")

            except Exception as e:
                print(f"PoseWorker main loop error: {e}")

        # Final cleanup
        self._cleanup_old()

    def _cleanup_old(self):
        # Remove results older than max_age
        try:
            cutoff = time.time() - self.max_age_frames
            with self.lock:
                for k in list(self.results_map.keys()):
                    if self.results_map[k].get('timestamp', 0) < cutoff:
                        del self.results_map[k]
        except Exception:
            pass
