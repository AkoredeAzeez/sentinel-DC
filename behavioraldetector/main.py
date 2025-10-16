import cv2
from ultralytics import YOLO
from behavior_manager import BehaviorManager
from geofence.interactive import InteractivePolygonGeofence
import numpy as np
from utils import load_config, generate_alert_message, ask_for_doors, ask_for_security_level
import os
import time
import threading
import queue

# Optional pose pipeline
from pose_pipeline.pose_worker import PoseWorker
from pose_pipeline.pose_utils import transform_keypoints, draw_skeleton


def create_geofence_points(video_source, frame_width, frame_height):
    """
    Create geofence points interactively, ensuring consistent coordinate system
    
    Returns:
        List of tuples representing geofence points, or None if creation failed
    """
    print("\n--- Setting up door geofence ---")
    print(f"Video frame dimensions: {frame_width}x{frame_height}")
    
    geofence = InteractivePolygonGeofence(video_source, frame_width, frame_height)
    
    if geofence.create_interactively():
        assert geofence.points is not None and len(geofence.points) >= 3
        print(f"Geofence created successfully with {len(geofence.points)} points")
        print(f"Geofence points: {geofence.points}")
        
        # Validate points are within frame bounds
        valid_points = []
        for i, (x, y) in enumerate(geofence.points):
            if 0 <= x <= frame_width and 0 <= y <= frame_height:
                valid_points.append((int(x), int(y)))
            else:
                print(f"Warning: Point {i+1} ({x}, {y}) is outside frame bounds, clipping...")
                x_clipped = max(0, min(x, frame_width))
                y_clipped = max(0, min(y, frame_height))
                valid_points.append((int(x_clipped), int(y_clipped)))
        
        print(f"Final validated geofence points: {valid_points}")
        return valid_points
    else:
        print("Geofence creation failed or was cancelled")
        return None

def initialize_behavior_manager(cfg, fps, has_doors, geofence_points, frame_width, frame_height, security_mode):
    """
    Initialize BehaviorManager with consistent configuration
    
    Args:
        cfg: Configuration dictionary
        fps: Frames per second
        has_doors: Whether door monitoring is enabled
        geofence_points: List of geofence points or None
        frame_width: Frame width
        frame_height: Frame height
        security_mode: Security level string
        
    Returns:
        Initialized BehaviorManager instance
    """
    # Determine tailgating mode based on security level
    tailgating_mode = "assume_first_authorized"
    if security_mode == 'proximity':
        tailgating_mode = "pure_proximity"
    elif security_mode == 'high_security':
        tailgating_mode = "assume_first_authorized"  # Can be adjusted based on needs
    
    if has_doors and geofence_points:
        # Initialize with door monitoring and geofence
        print(f"Initializing BehaviorManager with door monitoring and geofence (mode: {tailgating_mode})...")
        bm = BehaviorManager(
            cfg, 
            fps, 
            mode=tailgating_mode,
            door_geofence_points=geofence_points,
            frame_width=frame_width,
            frame_height=frame_height
        )
        print(f"Door geofence initialized with {len(geofence_points)} points")
        
    elif has_doors:
        # Initialize with door monitoring but no geofence
        print(f"Initializing BehaviorManager with door monitoring (no geofence, mode: {tailgating_mode})...")
        bm = BehaviorManager(
            cfg, 
            fps, 
            mode=tailgating_mode,
            frame_width=frame_width, 
            frame_height=frame_height
        )
        print("Door monitoring enabled with fallback Y-threshold method")
        
    else:
        # Initialize without door monitoring
        print("Initializing BehaviorManager for general behavior detection...")
        bm = BehaviorManager(
            cfg, 
            fps, 
            frame_width=frame_width, 
            frame_height=frame_height
        )
        print("General behavior detection initialized (clustering, loitering, sudden movement)")
    
    return bm

def main():
    cfg = load_config()
    
    # Ask user about doors and security level
    has_doors = ask_for_doors()
    security_mode, behavior_cfg = ask_for_security_level()
    
    # Check if configuration loading failed
    if security_mode is None or behavior_cfg is None:
        print("Failed to load behavior configuration. Exiting.")
        return
    
    # Initialize video capture
    cap = cv2.VideoCapture(cfg['input'])
    if not cap.isOpened():
        print("Error: Could not open video source")
        return
    
    # Get consistent video properties
    fps = cfg.get('frame_rate_override', 0) or cap.get(cv2.CAP_PROP_FPS) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Display scaling configuration
    display_scale = cfg.get('display_scale', 1.0)  # Default no scaling
    display_scale = max(0.1, min(2.0, display_scale))  # Clamp between 0.1 and 2.0
    display_width = int(frame_width * display_scale)
    display_height = int(frame_height * display_scale)
    
    print(f"Video properties: {frame_width}x{frame_height} @ {fps:.2f}fps")
    
    # Create geofence if doors are present
    geofence_points = None
    if has_doors:
        geofence_points = create_geofence_points(cfg['input'], frame_width, frame_height)
        if geofence_points is None:
            response = input("Continue without geofence? (y/n): ").strip().lower()
            if response not in ['y', 'yes']:
                print("Exiting.")
                cap.release()
                return
    
    # Initialize output video writer
    output_path = 'output_detected.mp4'
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    if not out.isOpened():
        print("Error: Could not create output video")
        cap.release()
        return
    
    # Initialize YOLO model
    model = YOLO(cfg['yolo_weights'])
    
    # Ensure behavior config receives top-level pose settings so detectors can read them
    try:
        if 'pose' in cfg:
            behavior_cfg.setdefault('pose', cfg.get('pose', {}))
    except Exception:
        pass

    # Initialize BehaviorManager with selected configuration
    bm = initialize_behavior_manager(behavior_cfg, fps, has_doors, geofence_points, 
                                   frame_width, frame_height, security_mode)

    # --- Pose pipeline setup (non-blocking worker) ---
    enable_pose = cfg.get('pose', {}).get('enable', False)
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
    
    # Display initialization summary
    print(f"\n{'='*50}")
    print("INITIALIZATION SUMMARY")
    print(f"{'='*50}")
    print(f"Video source: {cfg['input']}")
    print(f"Frame dimensions: {frame_width}x{frame_height}")
    print(f"FPS: {fps:.2f}")
    print(f"Security mode: {security_mode}")
    print(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
    print(f"Geofence: {'Active' if geofence_points else 'Inactive'}")
    if geofence_points:
        print(f"Geofence points: {len(geofence_points)} points")
    print(f"Output: {output_path}")
    
    # Show detector configuration summary
    print("\nActive Detectors:")
    print(f"- {len(bm.detectors)} detectors loaded")
    for i, detector in enumerate(bm.detectors):
        detector_name = detector.__class__.__name__
        print(f"  {i+1}. {detector_name}")
    
    # Show key parameters for current security level
    print(f"\nSecurity Level '{security_mode.upper()}' Parameters:")
    if 'loiter' in behavior_cfg:
        loiter_cfg = behavior_cfg['loiter']
        min_radius = loiter_cfg.get('min_spatial_threshold_px')
        max_radius = loiter_cfg.get('max_spatial_threshold_px')
        temporal_threshold = loiter_cfg.get('temporal_threshold_sec')
        grace_period = loiter_cfg.get('grace_period_sec')
        if min_radius is not None and max_radius is not None:
            print(f"- Loitering radius: {min_radius}px–{max_radius}px")
        elif min_radius is not None:
            print(f"- Loitering min radius: {min_radius}px")
        elif max_radius is not None:
            print(f"- Loitering max radius: {max_radius}px")
        if temporal_threshold is not None:
            print(f"- Loitering time threshold: {temporal_threshold}s")
        if grace_period is not None:
            print(f"- Loitering grace period: {grace_period}s")
    if 'sudden_movement' in behavior_cfg:
        sudden_cfg = behavior_cfg['sudden_movement']
        normal_window = sudden_cfg.get('normal_window_sec')
        sudden_window = sudden_cfg.get('sudden_window_sec')
        normalized_threshold = sudden_cfg.get('normalized_threshold')
        stationary_threshold = sudden_cfg.get('stationary_threshold')
        grace_period = sudden_cfg.get('grace_period_sec')
        if normal_window is not None and sudden_window is not None:
            print(f"- Sudden movement windows: normal {normal_window}s | sudden {sudden_window}s")
        else:
            if normal_window is not None:
                print(f"- Sudden movement normal window: {normal_window}s")
            if sudden_window is not None:
                print(f"- Sudden movement detection window: {sudden_window}s")
        if normalized_threshold is not None:
            print(f"- Sudden movement normalized threshold: {normalized_threshold}")
        if stationary_threshold is not None:
            print(f"- Sudden movement stationary speed: {stationary_threshold}px/s")
        if grace_period is not None:
            print(f"- Sudden movement grace period: {grace_period}s")
    if 'clustering' in behavior_cfg:
        cluster_cfg = behavior_cfg['clustering']
        print(f"- Clustering group size: {cluster_cfg['group_size']} people")
        print(f"- Clustering radius: {cluster_cfg['radius_px']}px")
    
    print(f"{'='*50}")
    print("Press 'q' to quit processing\n")

    frame_idx = 0
    processing_errors = 0
    max_errors = 10  # Stop if too many errors occur
    # Keep track of last printed active alerts to avoid repeating the same terminal logs
    last_printed_alerts = []
    
    # Track ID stability monitoring
    track_id_stats = {
        'all_ids_seen': set(),
        'active_ids': set(),
        'id_created_frame': {},  # track_id -> frame_number
        'id_last_seen': {},      # track_id -> frame_number
        'total_ids_created': 0,
        'id_switches': 0         # Count of potential ID switches
    }
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached or read error")
                break
                
            frame_idx += 1
            
            # Verify frame dimensions consistency
            current_height, current_width = frame.shape[:2]
            if current_width != frame_width or current_height != frame_height:
                print(f"Warning: Frame {frame_idx} dimension mismatch: "
                      f"expected {frame_width}x{frame_height}, got {current_width}x{current_height}")
                # Resize frame to expected dimensions
                frame = cv2.resize(frame, (frame_width, frame_height))
            
            # YOLO tracking - maintain original frame size
            try:
                results = model.track(
                    frame,
                    imgsz=640,  # YOLO internal processing size
                    conf=0.25,  # Lower threshold to detect partially occluded people
                    iou=0.5,    # NMS IoU threshold for overlapping detections
                    verbose=False, 
                    persist=True,
                    tracker="tracker_configs/botsort_stable_ids.yaml",
                    classes=[0]
                )[0]
            except Exception as e:
                print(f"YOLO tracking error on frame {frame_idx}: {e}")
                processing_errors += 1
                if processing_errors > max_errors:
                    print("Too many processing errors, stopping")
                    break
                continue
            
            # Process detections
            tracked = []
            detections = []
            current_frame_ids = set()
            
            if results.boxes is not None:
                for box in results.boxes:  
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    detections.append((x1, y1, x2, y2, conf, cls))
                    
                    # Only process objects with valid track IDs
                    if box.id is not None:
                        track_id = int(box.id.item())
                        current_frame_ids.add(track_id)
                        
                        # Track ID stability monitoring
                        if track_id not in track_id_stats['all_ids_seen']:
                            track_id_stats['all_ids_seen'].add(track_id)
                            track_id_stats['total_ids_created'] += 1
                            track_id_stats['id_created_frame'][track_id] = frame_idx
                            print(f"[Frame {frame_idx}] NEW TRACK ID: {track_id} (Total: {track_id_stats['total_ids_created']})")
                        
                        track_id_stats['id_last_seen'][track_id] = frame_idx
                        
                        tracked.append({
                            'track_id': track_id,
                            'tlbr': [y1, x1, y2, x2],  # Convert to tlbr format for behavior manager
                            'conf': conf,
                            'cls': cls
                        })
                        # Enqueue a crop for pose processing (non-blocking)
                        if enable_pose and pose_worker is not None:
                            try:
                                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                                w = max(1, x2i - x1i)
                                h = max(1, y2i - y1i)
                                crop = frame[y1i:y1i+h, x1i:x1i+w].copy()
                                pose_queue.put_nowait({'track_id': track_id, 'crop': crop, 'bbox': [x1i, y1i, w, h], 'timestamp': time.time()})
                            except Exception:
                                # queue full or invalid crop - skip
                                pass
            
            # Update active IDs and detect potential ID switches
            disappeared_ids = track_id_stats['active_ids'] - current_frame_ids
            if len(disappeared_ids) > 0 and len(current_frame_ids) > 0:
                # Check if new IDs appeared at same time old ones disappeared (potential switch)
                new_ids = current_frame_ids - track_id_stats['active_ids']
                if len(new_ids) > 0:
                    track_id_stats['id_switches'] += min(len(new_ids), len(disappeared_ids))
            
            track_id_stats['active_ids'] = current_frame_ids
            
            # Run behavior analysis (now all detectors are unified)
            try:
                # Attach pose keypoints from worker results before analysis
                if enable_pose:
                    with pose_lock:
                        for obj in tracked:
                            tid = obj['track_id']
                            if tid in pose_results_map:
                                entry = pose_results_map.get(tid)
                                kpts = entry.get('keypoints')
                                if kpts is not None:
                                    try:
                                        bbox = obj.get('tlbr')
                                        # Convert tlbr [y1,x1,y2,x2] to (x,y,w,h)
                                        y1_, x1_, y2_, x2_ = bbox
                                        x = int(x1_)
                                        y = int(y1_)
                                        w = int(x2_ - x1_)
                                        h = int(y2_ - y1_)
                                        frame_kpts = transform_keypoints(kpts, (x, y, w, h))
                                        obj['pose_keypoints'] = frame_kpts
                                        obj['pose_confidence'] = entry.get('confidence', 1.0)
                                        # Update analyzer histories if available on the BehaviorManager
                                        try:
                                            if hasattr(bm, 'pose_detector') and getattr(bm, 'pose_detector') is not None:
                                                analyzer = getattr(bm.pose_detector, 'gait_analyzer', None)
                                                if analyzer is not None and hasattr(analyzer, 'update_track_history'):
                                                    analyzer.update_track_history(tid, frame_kpts, bbox=[x, y, w, h], frame_num=frame_idx)
                                        except Exception:
                                            pass
                                    except Exception:
                                        pass

                events = bm.analyze(tracked) if tracked else []

                # DEBUG: Check if pose events are being generated
                pose_events = [e for e in events if e.get('type') in [
                    'criminal_behavior', 'suspicious_behavior', 'aggressive_behavior',
                    'person_in_distress', 'group_coordination', 'blocking_behavior',
                    'threatening_formation', 'stalking_behavior'
                ]]
                if pose_events:
                    print(f"[DEBUG] Pose events detected: {len(pose_events)}")
            except Exception as e:
                print(f"Behavior analysis error on frame {frame_idx}: {e}")
                processing_errors += 1
                events = []
                if processing_errors > max_errors:
                    print("Too many analysis errors, stopping")
                    break
            
            # Visualize tracked objects with enhanced ID display
            for obj in tracked:
                tid = obj['track_id']
                y1, x1, y2, x2 = obj['tlbr']  # tlbr format
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Calculate how long this ID has been tracked
                frames_tracked = frame_idx - track_id_stats['id_created_frame'].get(tid, frame_idx)
                
                # Color based on tracking stability
                if frames_tracked < 10:
                    color = (0, 255, 255)  # Yellow for new tracks
                elif frames_tracked < 30:
                    color = (0, 200, 255)  # Orange for recent tracks
                else:
                    color = (0, 255, 0)    # Green for stable tracks
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # ID label with frame count
                label = f"ID:{tid} ({frames_tracked}f)"
                cv2.putText(frame, label, (x1, y1-6), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw skeletons for objects with pose_keypoints
            if enable_pose:
                for obj in tracked:
                    if 'pose_keypoints' in obj:
                        try:
                            frame = draw_skeleton(frame, obj['pose_keypoints'], confs=None, conf_thresh=cfg.get('pose', {}).get('min_keypoint_confidence', 0.3))
                        except Exception:
                            pass
            
            # Draw geofence visualization (maintaining coordinate consistency)
            if has_doors and geofence_points:
                try:
                    frame = bm.get_door_geofence_visualization(frame)
                except Exception as e:
                    print(f"Geofence visualization error: {e}")
                    # Fallback: draw geofence manually
                    if len(geofence_points) > 2:
                        pts = np.array(geofence_points, np.int32)
                        cv2.polylines(frame, [pts], True, (255, 0, 0), 2)
                        cv2.putText(frame, "DOOR ZONE", 
                                   (geofence_points[0][0], geofence_points[0][1] - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Do not reset active alerts each frame - keep them persistent
            # bm.reset_active_alerts()
            
            # Process new events (simplified since all events now follow same format)
            for e in events:
                track_ids = e.get('track_ids', [e.get('track_id')] if e.get('track_id') is not None else [])
                msg = generate_alert_message(e, track_ids)
                
                if track_ids and msg:
                    # Pass event type through so alerts can be filtered by type
                    event_type = e.get('type')
                    added = bm.add_active_alert((msg, track_ids), event_type)
                    if added:
                        print(f"[FRAME {frame_idx}] [ALERT] {msg} - {e.get('description', '')}")
            
            # Remove alerts for tracks no longer in frame
            current_ids = {obj['track_id'] for obj in tracked}
            bm.filter_active_alerts(current_ids)

            # Only print active-alert changes to terminal (avoid repeating same messages each frame)
            current_msgs = [a.get('msg') if isinstance(a, dict) else (a[0] if isinstance(a, (list, tuple)) else str(a)) for a in bm.active_alerts]
            if current_msgs != last_printed_alerts:
                # Summary line
                if current_msgs:
                    print(f"[FRAME {frame_idx}] ACTIVE ALERTS ({len(current_msgs)}): {current_msgs[0]}")
                else:
                    print(f"[FRAME {frame_idx}] ACTIVE ALERTS: none")

                # Print added and removed notifications
                added = [m for m in current_msgs if m not in last_printed_alerts]
                removed = [m for m in last_printed_alerts if m not in current_msgs]
                for m in added:
                    print(f"[FRAME {frame_idx}] [ALERT ADDED] {m}")
                for m in removed:
                    print(f"[FRAME {frame_idx}] [ALERT REMOVED] {m}")

                last_printed_alerts = list(current_msgs)
            
            # Display status and alerts on frame
            status_y = 30
            status_color = (255, 255, 255)  # White text
            
            # System status
            mode_text = f"Security: {security_mode.upper()} | Doors: {'ON' if has_doors else 'OFF'}"
            cv2.putText(frame, mode_text, (10, status_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            status_y += 25
            
            # Geofence status
            if geofence_points:
                cv2.putText(frame, "Geofence: ACTIVE", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            elif has_doors:
                cv2.putText(frame, "Geofence: INACTIVE", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            status_y += 25
            
            # Frame info with tracker statistics
            tracker_info = f"Frame: {frame_idx} | Active: {len(tracked)} | Total IDs: {track_id_stats['total_ids_created']} | Switches: {track_id_stats['id_switches']}"
            cv2.putText(frame, tracker_info, 
                       (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
            status_y += 25
            
            # Active alerts (concise on-screen display)
            # Show only alert type and primary ID(s) on the frame. Full message is logged to terminal.
            alert_y = 100
            for alert in bm.active_alerts:
                # alert is expected to be dict: { 'msg': str, 'track_ids': [...], 'type': event_type }
                event_type = (alert.get('type') or 'ALERT').upper().replace('_', ' ')
                track_ids = alert.get('track_ids', []) if isinstance(alert, dict) else []

                if track_ids:
                    if len(track_ids) == 1:
                        display_msg = f"{event_type}: ID {track_ids[0]}"
                    else:
                        # show up to three IDs to keep overlay compact
                        display_msg = f"{event_type}: IDs {', '.join(str(t) for t in track_ids[:3])}"
                else:
                    display_msg = f"{event_type}"

                # Draw concise alert text
                try:
                    cv2.putText(frame, display_msg, (10, alert_y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                except Exception:
                    try:
                        cv2.putText(frame, display_msg, (10, alert_y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
                    except Exception:
                        pass

                alert_y += 36

                # Limit number of displayed alerts to prevent screen overflow
                if alert_y > frame_height - 50:
                    remaining = len(bm.active_alerts) - ((alert_y - 100) // 36)
                    if remaining > 0:
                        try:
                            cv2.putText(frame, f"... and {remaining} more alerts",
                                       (10, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
                        except Exception:
                            pass
                    break
            
            if cfg.get('debug_overlay'):
                for detector in bm.detectors:
                    if detector.debug_overlay is not None:
                        detector.debug_overlay(frame)
            
            # Write frame to output video
            out.write(frame)
            
            # Create display frame
            if abs(display_scale - 1.0) > 0.01: # scale only if significantly different
                display_frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_LINEAR)
            else:
                display_frame = frame
            
            # Display frame
            cv2.imshow("Behavior Detection System", display_frame)
            
            # Check for quit command
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quit command received")
                break
            
            # Progress indicator with tracker stats
            if frame_idx % 100 == 0:
                avg_ids_per_person = track_id_stats['total_ids_created'] / max(1, len(track_id_stats['active_ids']))
                print(f"Processed {frame_idx} frames... "
                      f"Active IDs: {len(track_id_stats['active_ids'])}, "
                      f"Total created: {track_id_stats['total_ids_created']}, "
                      f"Avg IDs/person: {avg_ids_per_person:.1f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    except Exception as e:
        print(f"Unexpected error: {e}")
    
    finally:
        # Shutdown pose worker if running
        pose_stop_event.set()
        if pose_worker is not None:
            try:
                pose_worker.stop()
            except Exception:
                pass
        # Clean up resources
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Final summary with comprehensive status
        print(f"\n{'='*50}")
        print("PROCESSING SUMMARY")
        print(f"{'='*50}")
        print(f"Total frames processed: {frame_idx}")
        print(f"Processing errors: {processing_errors}")
        print(f"Output video saved: {output_path}")
        print(f"Security mode: {security_mode}")
        print(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
        print(f"Geofence: {'Active' if geofence_points else 'Inactive'}")
        
        # Tracker ID Stability Report
        print(f"\n{'='*50}")
        print("TRACKER ID STABILITY REPORT")
        print(f"{'='*50}")
        print(f"Total unique IDs created: {track_id_stats['total_ids_created']}")
        print(f"Active IDs at end: {len(track_id_stats['active_ids'])}")
        print(f"Potential ID switches detected: {track_id_stats['id_switches']}")
        
        if track_id_stats['total_ids_created'] > 0:
            # Calculate metrics
            avg_lifespan = sum(
                track_id_stats['id_last_seen'].get(tid, 0) - track_id_stats['id_created_frame'].get(tid, 0)
                for tid in track_id_stats['all_ids_seen']
            ) / track_id_stats['total_ids_created']
            
            print(f"Average ID lifespan: {avg_lifespan:.1f} frames ({avg_lifespan/fps:.1f} seconds)")
            
            # Stability score (lower is better)
            # Ideal: total_ids ≈ max concurrent people
            # Poor: total_ids >> max concurrent people
            max_concurrent = max(len(track_id_stats['active_ids']), 1)
            stability_ratio = track_id_stats['total_ids_created'] / max_concurrent
            print(f"ID stability ratio: {stability_ratio:.2f} (target: ≤1.5, yours: {'GOOD ✓' if stability_ratio <= 1.5 else 'NEEDS TUNING' if stability_ratio <= 3.0 else 'POOR ✗'})")
            
            if stability_ratio > 2.0:
                print("\n⚠️  RECOMMENDATION: Tracker is creating too many IDs!")
                print("   → Try increasing 'new_track_thresh' to 0.7")
                print("   → Try increasing 'match_thresh' to 0.75-0.8")
                print("   → See TRACKER_STABILITY_GUIDE.md for details")
        
        print(f"{'='*50}")
        
        # Get final status from behavior manager
        try:
            final_status = bm.get_comprehensive_status()
            print(f"\nFinal Detector Status:")
            if 'loitering' in final_status:
                loiter_status = final_status['loitering']
                print(f"- Loitering: {loiter_status['active_loiterers']} active loiterers")
            if 'sudden_movement' in final_status:
                print(f"- Movement detection active")
            print(f"- Total active alerts: {len(bm.active_alerts)}")
        except Exception as e:
            print(f"Error getting final status: {e}")
            
        print(f"{'='*50}")

if __name__ == "__main__":
    main()