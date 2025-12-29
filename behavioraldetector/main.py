import cv2
from ultralytics import YOLO
from behavior_manager import BehaviorManager
from geofence.interactive import InteractivePolygonGeofence
import numpy as np
import torch
from bd_utils import load_config, generate_alert_message, ask_for_doors, ask_for_security_level
from object.objects import PROHIBITED_OBJECTS, map_coco_to_prohibited
from behavior_fusion import FusionEngine
import yaml
import os
import time
import threading
import queue
import logging
from logger_setup import setup_logging
import download # for model downloading utilities. DO NOT REMOVE
import traceback
import json
from collections import defaultdict
# Optional pose pipeline - imported lazily when enabled to avoid loading model unnecessarily

# Import coordinate system for pose analysis
from pose_pipeline.coordinate_system import (
    CoordinateConfig, 
    get_coordinator, 
    set_default_coordinator,
)

# Import gait inference (lazy import to avoid loading if not used)
try:
    from live_inference import LiveGaitInference, GaitGallery
except ImportError as e:
    print(f"Gait inference import failed: {e}. Gait recognition will be disabled.")
    LiveGaitInference = None
    GaitGallery = None

# Initialize logging
logger = logging.getLogger(__name__)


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


def create_exclusion_zone_flow(video_source, frame_width, frame_height):
    """Interactive flow to create an exclusion zone and select prohibited items to ignore inside it.

    Returns:
        dict with keys 'points' and 'items' or None if cancelled/failed
    """
    print("\n--- Create exclusion zone to ignore item(s) inside a region ---")
    print(f"Video frame dimensions: {frame_width}x{frame_height}")

    geofence = InteractivePolygonGeofence(video_source, frame_width, frame_height)
    # Use the interactive creation routine (returns True/False and populates geofence.points)
    if not geofence.create_interactively():
        print("Exclusion zone creation cancelled or not available.")
        return None

    points = geofence.points
    if not points or len(points) < 3:
        print("Exclusion zone creation produced invalid polygon (need >=3 points).")
        return None

    # Present prohibited items for selection
    print("\nSelect one or more items to exclude inside this zone:")
    for i, item in enumerate(PROHIBITED_OBJECTS, start=1):
        print(f"  {i}. {item}")

    print("Enter comma-separated numbers (e.g. 1,5,7) or 'all' to select all. Press Enter to cancel.")
    sel = input("Selection: ").strip().lower()
    if not sel:
        print("No selection made; cancelling exclusion zone.")
        return None

    selected_items = []
    if sel == 'all':
        selected_items = PROHIBITED_OBJECTS.copy()
    else:
        parts = [p.strip() for p in sel.split(',') if p.strip()]
        for p in parts:
            if not p.isdigit():
                print(f"Ignoring invalid selection: {p}")
                continue
            idx = int(p) - 1
            if 0 <= idx < len(PROHIBITED_OBJECTS):
                selected_items.append(PROHIBITED_OBJECTS[idx])
            else:
                print(f"Index out of range: {p}")

    if not selected_items:
        print("No valid items selected; cancelling exclusion zone.")
        return None

    print(f"Exclusion zone created with {len(points)} points; items excluded: {selected_items}")
    return {'points': points, 'items': selected_items}


def setup_coordinate_system(frame_width: int, frame_height: int, video_source=None) -> CoordinateConfig:
    """
    Setup coordinate system for pose detection using 3D visual editor.
    
    Opens an interactive 3D axis editor where you can:
    - Rotate X, Y, Z axes using mouse drag or keyboard
    - Click on video to set reference points
    - Save the configuration for consistent pose detection
    
    Args:
        frame_width: Video frame width
        frame_height: Video frame height
        video_source: Video source for reference frame
        
    Returns:
        Configured CoordinateConfig instance
    """
    print("\n" + "=" * 60)
    print("3D COORDINATE SYSTEM SETUP")
    print("=" * 60)
    print(f"Frame dimensions: {frame_width}x{frame_height}")
    print()
    print("The coordinate system defines what X, Y, Z axes mean in your video.")
    print("This is crucial for accurate pose and fall detection.")
    print()
    print("  X (Red)   : Left/Right direction")
    print("  Y (Green) : Up/Down direction") 
    print("  Z (Blue)  : Depth (toward/away from camera)")
    print()
    print("Options:")
    print("  1. Use STANDARD image coordinates (quick)")
    print("     - X: right, Y: down, Z: toward camera")
    print()
    print("  2. Open 3D VISUAL EDITOR (recommended)")
    print("     - Rotate axes interactively")
    print("     - Click to set reference points")
    print("     - See live 3D axis preview")
    print()
    
    choice = input("Select option (1-2, default=2): ").strip() or "2"
    
    coord = None
    
    if choice == "1":
        coord = get_coordinator('image')
        print("\nUsing STANDARD IMAGE coordinates:")
        print("  - X: positive = right")
        print("  - Y: positive = down (up has smaller Y)")
        print("  - Z: positive = toward camera")
    
    elif choice == "2":
        # 3D Visual editor
        coord = _run_3d_visual_editor(video_source, frame_width, frame_height)
        if coord is None:
            print("\nVisual editor cancelled, using standard coordinates")
            coord = get_coordinator('image')
    
    else:
        print("\nInvalid choice, using standard image coordinates")
        coord = get_coordinator('image')
    
    # Store frame dimensions in coordinator
    coord.frame_width = frame_width
    coord.frame_height = frame_height
    
    # Set as global default
    set_default_coordinator(coord)
    
    print("\n" + coord.describe())
    
    return coord


def _run_3d_visual_editor(video_source, frame_width: int, frame_height: int) -> CoordinateConfig:
    """
    Run the 3D visual coordinate editor.
    
    Returns:
        CoordinateConfig if saved, None if cancelled
    """
    if video_source is None:
        print("No video source available for visual editor")
        return None
    
    try:
        from pose_pipeline.visual_coordinate_editor import Visual3DCoordinateEditor, axis_state_to_config
        from pose_pipeline.coordinate_system import set_default_3d_coordinator
        
        editor = Visual3DCoordinateEditor(video_source, frame_width, frame_height)
        state = editor.run()
        
        if state:
            # Convert to 3D config and save
            config_3d = axis_state_to_config(state)
            set_default_3d_coordinator(config_3d)
            # Return 2D config for compatibility
            return config_3d.to_2d_config()
        return None
        
    except ImportError as e:
        print(f"Could not load 3D visual editor: {e}")
        return None
    except Exception as e:
        print(f"3D visual editor error: {e}")
        import traceback
        traceback.print_exc()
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
    # Setup logging first
    setup_logging(logging.INFO)
    
    cfg = load_config()
    # detection classes: None => detect all classes; list => pass to YOLO.classes
    detect_classes = [0]
    
    # Ask user about doors and security level
    has_doors = ask_for_doors()
    security_mode, behavior_cfg = ask_for_security_level()
    
    # Check if configuration loading failed
    if security_mode is None or behavior_cfg is None:
        logger.error("Failed to load behavior configuration. Exiting.")
        return
    
    # Initialize video capture
    cap = cv2.VideoCapture(cfg['input'])
    if not cap.isOpened():
        logger.error("Could not open video source")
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
    
    logger.info(f"Video properties: {frame_width}x{frame_height} @ {fps:.2f}fps")
    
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
    
    # Ask whether user wants to create an exclusion zone for specific prohibited items
    exclusion_data = None
    resp = input("Do you want to exclude specific prohibited item(s) inside a custom zone? (y/n): ").strip().lower()
    if resp in ['y', 'yes']:
        exclusion_data = create_exclusion_zone_flow(cfg['input'], frame_width, frame_height)
        if exclusion_data is None:
            print("No exclusion zone configured. Proceeding without exclusions.")
        else:
            # When exclusion zones are created, we need to detect all classes (not just humans)
            detect_classes = None
            print("Detection mode: All classes (required for exclusion zone monitoring)")
    # Note: If user says 'no' or exclusion creation fails, we keep detect_classes as [0] (humans only)
    
    # Ask user about pose detection
    enable_pose = False
    pose_resp = input("\nDo you want to enable pose detection for behavior analysis? (y/n): ").strip().lower()
    if pose_resp in ['y', 'yes']:
        enable_pose = True
        print("Pose detection enabled - will analyze human poses for suspicious behaviors")
        
        # Setup coordinate system for pose analysis
        coord_system = setup_coordinate_system(frame_width, frame_height, cfg['input'])
    else:
        print("Pose detection disabled - will use movement and proximity analysis only")
        coord_system = None
    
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
    # Optionally load a secondary detector (dako.pt) when exclusion zones are active
    secondary_model = None
    secondary_name_map = {}
    
    # Only load secondary model if exclusion zones are configured (to detect prohibited items)
    if exclusion_data is not None:
        dako_path = cfg.get('dako_weights', 'dako.pt')
        if os.path.exists(dako_path):
            try:
                secondary_model = YOLO(dako_path)
                # build name map
                try:
                    for k, v in secondary_model.names.items():
                        secondary_name_map[int(k)] = v.lower()
                except Exception:
                    secondary_name_map = {}
                print(f"Loaded secondary detector: {dako_path} (for exclusion zone monitoring)")
            except Exception as e:
                print(f"Warning: failed to load secondary detector {dako_path}: {e}")
                secondary_model = None
        else:
            print(f"Secondary detector weights not found at {dako_path}; exclusion zones will not detect prohibited items")
    
    # Ensure behavior config receives top-level pose settings so detectors can read them
    try:
        if 'pose' in cfg:
            behavior_cfg.setdefault('pose', cfg.get('pose', {}))
    except Exception:
        pass

    # Initialize BehaviorManager with selected configuration
    bm = initialize_behavior_manager(behavior_cfg, fps, has_doors, geofence_points, 
                                   frame_width, frame_height, security_mode)

    # Initialize gait inference if available
    try:
        from live_inference import LiveGaitInference, GaitGallery
        gait_config = cfg.get('gait', {})
        checkpoint_path = gait_config.get('checkpoint_path', 'OpenGait/output/SkeletonGait-60000.pt')
        config_path = gait_config.get('config_path', 'OpenGait/configs/skeletongait/skeletongait++_CCPG.yaml')
        # Pass as named args to avoid accidental argument order swap
        inferencer = LiveGaitInference(config_path=config_path, checkpoint_path=checkpoint_path)
        gallery = GaitGallery()
        logger.info("Gait inference initialized")
    except AttributeError as e:
        if 'logger' in str(e):
            logger.warning(f"Gait inference failed due to logger issue: {e}")
            logger.warning("This is likely due to OpenGait MessageManager not being properly initialized")
            logger.warning("Gait recognition will be disabled")
            inferencer = None
            gallery = None
        else:
            raise  # Re-raise if it's a different AttributeError
    except Exception as e:
        logger.warning(f"Could not initialize gait inference: {e}")
        inferencer = None
        gallery = None

    # Initialize fusion engine (Escalation Aggregator)
    fusion = FusionEngine(cfg.get('fusion', {}))

    # Attach exclusion data to behavior manager for detectors to use later
    if exclusion_data:
        # store as list of exclusion zones
        bm.exclusion_zones = [exclusion_data]
        print(f"Attached exclusion zone to BehaviorManager: items={exclusion_data['items']}")
        # Also set on tailgating detector if available for future filtering
        try:
            if hasattr(bm, 'tailgating_detector') and bm.tailgating_detector is not None:
                bm.tailgating_detector.excluded_items = exclusion_data['items']
                print(f"Set tailgating_detector.excluded_items = {exclusion_data['items']}")
        except Exception:
            pass

    # --- Pose pipeline setup (non-blocking worker) ---
    pose_worker = None
    # Only create and start pose worker if user explicitly enabled pose detection
    if enable_pose:
        try:
            # Lazy import to avoid loading pose dependencies when not needed
            from pose_pipeline.pose_worker import PoseWorker
            from pose_pipeline.pose_utils import transform_keypoints, draw_skeleton

            pose_queue = queue.Queue(maxsize=cfg.get('pose', {}).get('queue_max_size', 50))
            pose_results_map = {}
            pose_lock = threading.Lock()
            pose_stop_event = threading.Event()

            pose_model_path = os.getenv('POSE_MODEL_PATH', cfg.get('pose', {}).get('model_path', 'yolo11n-pose.pt'))
            pose_worker = PoseWorker(pose_model_path, pose_queue, pose_results_map, pose_lock, pose_stop_event, cfg.get('pose', {}))
            pose_worker.start()
            logger.info(f"PoseWorker started with {pose_model_path}")
        except Exception as e:
            logger.warning(f"Could not start pose detection: {e}")
            logger.warning("Continuing without pose detection...")
            enable_pose = False
    
    # Display initialization summary
    logger.info("=" * 50)
    logger.info("INITIALIZATION SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Video source: {cfg['input']}")
    logger.info(f"Frame dimensions: {frame_width}x{frame_height}")
    logger.info(f"FPS: {fps:.2f}")
    logger.info(f"Security mode: {security_mode}")
    logger.info(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
    logger.info(f"Geofence: {'Active' if geofence_points else 'Inactive'}")
    if geofence_points:
        logger.info(f"Geofence points: {len(geofence_points)} points")
    logger.info(f"Exclusion zones: {'Active' if exclusion_data else 'Inactive'}")
    logger.info(f"Detection classes: {'All classes' if detect_classes != [0] else 'Humans only'}")
    logger.info(f"Pose detection: {'Enabled' if enable_pose else 'Disabled'}")
    if enable_pose and coord_system:
        logger.info(f"Coordinate system: Up={tuple(coord_system._up.round(2))}, Right={tuple(coord_system._right.round(2))}")
    logger.info(f"Output: {output_path}")
    
    # Show detector configuration summary
    logger.info("Active Detectors:")
    logger.info(f"- {len(bm.detectors)} detectors loaded")
    for i, detector in enumerate(bm.detectors):
        detector_name = detector.__class__.__name__
        logger.info(f"  {i+1}. {detector_name}")
    
    # Show key parameters for current security level
    logger.info(f"Security Level '{security_mode.upper()}' Parameters:")
    if 'loiter' in behavior_cfg:
        loiter_cfg = behavior_cfg['loiter']
        min_radius = loiter_cfg.get('min_spatial_threshold_px')
        max_radius = loiter_cfg.get('max_spatial_threshold_px')
        temporal_threshold = loiter_cfg.get('temporal_threshold_sec')
        grace_period = loiter_cfg.get('grace_period_sec')
        if min_radius is not None and max_radius is not None:
            logger.info(f"- Loitering radius: {min_radius}px–{max_radius}px")
        elif min_radius is not None:
            logger.info(f"- Loitering min radius: {min_radius}px")
        elif max_radius is not None:
            logger.info(f"- Loitering max radius: {max_radius}px")
        if temporal_threshold is not None:
            logger.info(f"- Loitering time threshold: {temporal_threshold}s")
        if grace_period is not None:
            logger.info(f"- Loitering grace period: {grace_period}s")
    if 'sudden_movement' in behavior_cfg:
        sudden_cfg = behavior_cfg['sudden_movement']
        normal_window = sudden_cfg.get('normal_window_sec')
        sudden_window = sudden_cfg.get('sudden_window_sec')
        normalized_threshold = sudden_cfg.get('normalized_threshold')
        stationary_threshold = sudden_cfg.get('stationary_threshold')
        grace_period = sudden_cfg.get('grace_period_sec')
        if normal_window is not None and sudden_window is not None:
            logger.info(f"- Sudden movement windows: normal {normal_window}s | sudden {sudden_window}s")
        else:
            if normal_window is not None:
                logger.info(f"- Sudden movement normal window: {normal_window}s")
            if sudden_window is not None:
                logger.info(f"- Sudden movement detection window: {sudden_window}s")
        if normalized_threshold is not None:
            logger.info(f"- Sudden movement normalized threshold: {normalized_threshold}")
        if stationary_threshold is not None:
            logger.info(f"- Sudden movement stationary speed: {stationary_threshold}px/s")
        if grace_period is not None:
            logger.info(f"- Sudden movement grace period: {grace_period}s")
    if 'clustering' in behavior_cfg:
        cluster_cfg = behavior_cfg['clustering']
        logger.info(f"- Clustering group size: {cluster_cfg['group_size']} people")
        logger.info(f"- Clustering radius: {cluster_cfg['radius_px']}px")
    
    logger.info("=" * 50)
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
    
    # Pose data collection per ID
    pose_data = defaultdict(list)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("End of video reached or read error")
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
                # Get YOLO configuration from config
                yolo_cfg = cfg.get('yolo', {})
                
                # Multi-scale testing for small object detection
                multi_scale = yolo_cfg.get('multi_scale', False)
                scale_factors = yolo_cfg.get('scale_factors', [1.0])
                small_object_confidence_boost = yolo_cfg.get('small_object_confidence_boost', 0.0)
                min_bbox_size = yolo_cfg.get('min_bbox_size', 4)
                
                if multi_scale and len(scale_factors) > 1:
                    # Multi-scale detection
                    all_results = []
                    for scale in scale_factors:
                        if scale != 1.0:
                            # Resize frame for this scale
                            scaled_height = int(frame.shape[0] * scale)
                            scaled_width = int(frame.shape[1] * scale)
                            scaled_frame = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
                        else:
                            scaled_frame = frame
                        
                        # Build track kwargs for this scale
                        track_kwargs = dict(
                            imgsz=yolo_cfg.get('imgsz', 640),
                            conf=yolo_cfg.get('conf', 0.15),
                            iou=yolo_cfg.get('iou', 0.5),
                            verbose=False,
                            persist=True,
                            tracker="tracker_configs/botsort_stable_ids.yaml",
                        )
                        if detect_classes is not None:
                            track_kwargs['classes'] = detect_classes
                        
                        scale_results = model.track(scaled_frame, **track_kwargs)[0]
                        
                        # Scale back bounding boxes if needed
                        if scale != 1.0:
                            if scale_results.boxes is not None:
                                scale_results.boxes.data = scale_results.boxes.data.clone()
                                scale_results.boxes.data[:, :4] = scale_results.boxes.data[:, :4] / scale
                        
                        all_results.append(scale_results)
                    
                    # Merge results from all scales
                    results = all_results[0]  # Start with first scale
                    for additional_results in all_results[1:]:
                        if additional_results.boxes is not None:
                            if results.boxes is None:
                                results = additional_results
                            else:
                                # Concatenate boxes (simplified - real implementation would need proper NMS)
                                results.boxes.data = torch.cat([results.boxes.data, additional_results.boxes.data])
                    
                    # Clone to avoid any InferenceMode issues
                    if results.boxes is not None:
                        results.boxes.data = results.boxes.data.clone()
                else:
                    # Single scale detection
                    track_kwargs = dict(
                        imgsz=yolo_cfg.get('imgsz', 640),
                        conf=yolo_cfg.get('conf', 0.15),
                        iou=yolo_cfg.get('iou', 0.5),
                        verbose=False,
                        persist=True,
                        tracker="tracker_configs/botsort_stable_ids.yaml",
                    )
                    if detect_classes is not None:
                        track_kwargs['classes'] = detect_classes

                    results = model.track(frame, **track_kwargs)[0]
            except Exception as e:
                logger.error(f"YOLO tracking error on frame {frame_idx}: {e}")
                processing_errors += 1
                if processing_errors > max_errors:
                    logger.error("Too many processing errors, stopping")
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
                    
                    # Calculate bounding box size for small object detection
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    bbox_size = min(bbox_width, bbox_height)
                    
                    # Apply small object confidence boost if enabled
                    if small_object_confidence_boost > 0.0 and bbox_size < 50:  # Consider small if < 50 pixels
                        conf = min(1.0, conf + small_object_confidence_boost)
                    
                    # Filter out detections below minimum bbox size
                    if bbox_size < min_bbox_size:
                        continue
                    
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
                            logger.debug(f"NEW TRACK ID: {track_id} (Total: {track_id_stats['total_ids_created']}) at frame {frame_idx}")
                        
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

                    # (secondary detection handled once per frame below)
            
            # Update active IDs and detect potential ID switches
            disappeared_ids = track_id_stats['active_ids'] - current_frame_ids
            if len(disappeared_ids) > 0 and len(current_frame_ids) > 0:
                # Check if new IDs appeared at same time old ones disappeared (potential switch)
                new_ids = current_frame_ids - track_id_stats['active_ids']
                if len(new_ids) > 0:
                    track_id_stats['id_switches'] += min(len(new_ids), len(disappeared_ids))
            
            track_id_stats['active_ids'] = current_frame_ids

            # --- Run secondary detector once per frame and associate detections to primary tracks ---
            def _iou(boxA, boxB):
                # boxes are (x1,y1,x2,y2)
                xA = max(boxA[0], boxB[0])
                yA = max(boxA[1], boxB[1])
                xB = min(boxA[2], boxB[2])
                yB = min(boxA[3], boxB[3])
                interW = max(0, xB - xA)
                interH = max(0, yB - yA)
                interArea = interW * interH
                boxAArea = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
                boxBArea = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
                denom = float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 1.0
                return interArea / denom

            if secondary_model is not None:
                try:
                    sec_results = secondary_model.predict(frame, imgsz=640, conf=0.15)[0]
                    if getattr(sec_results, 'boxes', None) is not None:
                        for sbox in sec_results.boxes:
                            sx1, sy1, sx2, sy2 = sbox.xyxy[0].tolist()
                            scls = int(sbox.cls[0])
                            sname = secondary_name_map.get(scls, '')
                            # match against prohibited items list by substring
                            matched = None
                            for pname in PROHIBITED_OBJECTS:
                                if pname.lower() in sname or sname in pname.lower():
                                    matched = pname
                                    break
                            if not matched:
                                continue
                            scx = int((sx1 + sx2) / 2.0)
                            scy = int((sy1 + sy2) / 2.0)

                            # Attempt to attach to best matching primary track via IoU
                            matched_tid = None
                            best_iou = 0.0
                            for obj in tracked:
                                # tracked tlbr = [y1,x1,y2,x2]
                                ty1, tx1, ty2, tx2 = obj['tlbr']
                                tbox = (int(tx1), int(ty1), int(tx2), int(ty2))
                                sbox_xy = (int(sx1), int(sy1), int(sx2), int(sy2))
                                iou = _iou(sbox_xy, tbox)
                                if iou > best_iou:
                                    best_iou = iou
                                    matched_tid = obj['track_id']

                            # If IoU is low, fallback to center-in-track-box
                            if best_iou < 0.2:
                                for obj in tracked:
                                    ty1, tx1, ty2, tx2 = obj['tlbr']
                                    if int(tx1) <= scx <= int(tx2) and int(ty1) <= scy <= int(ty2):
                                        matched_tid = obj['track_id']
                                        break

                            # Check zones
                            if getattr(bm, 'exclusion_zones', None):
                                for zi, ez in enumerate(bm.exclusion_zones):
                                    pts = ez.get('points')
                                    items = ez.get('items', [])
                                    if not pts:
                                        continue
                                    # if zone specifies items, ensure matched is in that list
                                    if items and matched not in items:
                                        continue
                                    contour = np.array(pts, np.int32)
                                    try:
                                        inside = cv2.pointPolygonTest(contour, (scx, scy), False)
                                    except Exception:
                                        inside = -1
                                    if inside >= 0:
                                        msg = f"RESTRICTED OBJECT DETECTED (secondary): {matched} in defined zone"
                                        track_list = [matched_tid] if matched_tid is not None else []
                                        bm.add_active_alert((msg, track_list), 'restricted_object')
                                        if track_list:
                                            print(f"[FRAME {frame_idx}] [RESTRICTED-secondary] {msg} zone:{zi} track:{matched_tid} iou:{best_iou:.2f}")
                                        else:
                                            print(f"[FRAME {frame_idx}] [RESTRICTED-secondary] {msg} zone:{zi} (no track_match) iou:{best_iou:.2f}")
                                        break
                except Exception:
                    pass
            
            # Pre-analyze: check exclusion zones for restricted objects and raise alerts
            try:
                exclusion_zones = getattr(bm, 'exclusion_zones', None)
                if exclusion_zones and tracked:
                    for obj in tracked:
                        tlbr = obj.get('tlbr')
                        if not tlbr:
                            continue
                        # compute center
                        top, left, bottom, right = tlbr
                        cx = int((left + right) / 2)
                        cy = int((top + bottom) / 2)
                        coco_idx = obj.get('cls')
                        prohibited_name = map_coco_to_prohibited(coco_idx)
                        if not prohibited_name:
                            continue

                        for zone_idx, ez in enumerate(exclusion_zones):
                            pts = ez.get('points')
                            items = ez.get('items', [])
                            if not pts or prohibited_name not in items:
                                continue
                            # pointPolygonTest expects contour as Nx1x2 or Nx2; use numpy
                            contour = np.array(pts, np.int32)
                            try:
                                inside = cv2.pointPolygonTest(contour, (cx, cy), False)
                            except Exception:
                                # fallback simple winding test if cv2 fails
                                inside = -1
                            if inside >= 0:
                                # Found restricted object inside zone -> add active alert
                                track_id = obj.get('track_id')
                                msg = f"RESTRICTED OBJECT DETECTED: {prohibited_name} in defined zone"
                                bm.add_active_alert((msg, [track_id] if track_id is not None else []), 'restricted_object')
                                print(f"[FRAME {frame_idx}] [ALERT] {msg} - track:{track_id} zone:{zone_idx}")
                                # don't double-alert for same object/zone this frame
                                break
            except Exception as e:
                print(f"Exclusion zone check error on frame {frame_idx}: {e}")

            # Run behavior analysis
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
                                        
                                        # Debug: print when pose keypoints are attached for track 1
                                        if tid == 1:
                                            print(f"[POSE] Frame {frame_idx}: Attached keypoints to track 1")
                                        
                                        # Collect pose data per ID
                                        pose_data[tid].append({
                                            'keypoints': frame_kpts.tolist() if hasattr(frame_kpts, 'tolist') else frame_kpts,
                                            'bbox': [x, y, w, h],
                                            'frame_num': frame_idx
                                        })
                                        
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

                # Gait inference
                if inferencer is not None and gallery is not None:
                    for obj in tracked:
                        if 'pose_keypoints' in obj:
                            try:
                                bbox = obj['tlbr']  # [y1, x1, y2, x2]
                                # Convert to [x1, y1, x2, y2]
                                x1, y1, x2, y2 = bbox[1], bbox[0], bbox[3], bbox[2]
                                inferencer.add_frame(obj['track_id'], obj['pose_keypoints'], [x1, y1, x2, y2])
                                embedding = inferencer.infer(obj['track_id'])
                                if embedding is not None:
                                    identity = gallery.identify(embedding)
                                    if identity is not None:
                                        # Log or alert
                                        msg = f"Gait identification: {identity}"
                                        bm.add_active_alert((msg, [obj['track_id']]), 'gait_identification')
                                        print(f"[FRAME {frame_idx}] [GAIT] {msg}")
                            except Exception as e:
                                logger.error(f"Gait inference error for track {obj['track_id']}: {e}")

                events = bm.analyze(tracked) if tracked else []

                # Pass detector events into the Fusion Engine (Escalation Aggregator)
                try:
                    fusion_alerts = fusion.ingest_events(events, tracked, frame_idx)
                    for fa in fusion_alerts:
                        track_ids = fa.get('track_ids', [])
                        label = fa.get('label')
                        score = fa.get('risk_score')
                        # Compose concise message and add active alert
                        msg = f"PRIMUS ALERT: {label} (score={score:.2f})"
                        if track_ids:
                            added = bm.add_active_alert((msg, track_ids), 'prius_risk')
                        else:
                            added = bm.add_active_alert((msg, []), 'prius_risk')
                        if added:
                            print(f"[FRAME {frame_idx}] [PRIMUS] {msg} tracks={track_ids}")
                except Exception as e:
                    # Fusion engine should not stop the pipeline
                    logger.error(f"Fusion engine error: {e}")

                # DEBUG: Check if pose events are being generated
                pose_events = [e for e in events if e.get('type') in [
                    'criminal_behavior', 'suspicious_behavior', 'aggressive_behavior',
                    'person_in_distress', 'group_coordination', 'blocking_behavior',
                    'threatening_formation', 'stalking_behavior'
                ]]
                if pose_events:
                    logger.debug(f"Pose events detected: {len(pose_events)}")
            except Exception as e:
                logger.error(f"Behavior analysis error on frame {frame_idx}: {e}")
                processing_errors += 1
                events = []
                if processing_errors > max_errors:
                    logger.error("Too many analysis errors, stopping")
                    logger.error(f"Traceback: {traceback.format_exc()}")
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
            
            # Draw any configured exclusion zones (red, labeled)
            try:
                exclusion_zones = getattr(bm, 'exclusion_zones', None)
                if exclusion_zones:
                    for ez in exclusion_zones:
                        pts = ez.get('points')
                        items = ez.get('items')
                        if pts and len(pts) >= 3:
                            pts_arr = np.array(pts, np.int32)
                            # semi-transparent fill
                            overlay = frame.copy()
                            cv2.fillPoly(overlay, [pts_arr.reshape((-1, 1, 2))], (0, 0, 255))
                            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                            cv2.polylines(frame, [pts_arr], True, (0, 0, 255), 2)
                            # label with first item's name (or 'EXCLUDE')
                            label = 'EXCLUDE'
                            if items:
                                label = 'EXCLUDE: ' + (items[0] if len(items) == 1 else f"{len(items)} items")
                            cx = int(np.mean([p[0] for p in pts]))
                            cy = int(np.mean([p[1] for p in pts]))
                            cv2.putText(frame, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            except Exception as e:
                print(f"Exclusion zone draw error: {e}")
            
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
                # if current_msgs:
                #     print(f"[FRAME {frame_idx}] ACTIVE ALERTS ({len(current_msgs)}): {current_msgs[0]}")
                # else:
                #     print(f"[FRAME {frame_idx}] ACTIVE ALERTS: none")

                # Print added and removed notifications
                # added = [m for m in current_msgs if m not in last_printed_alerts]
                # removed = [m for m in last_printed_alerts if m not in current_msgs]
                # for m in added:
                #     print(f"[FRAME {frame_idx}] [ALERT ADDED] {m}")
                # for m in removed:
                #     print(f"[FRAME {frame_idx}] [ALERT REMOVED] {m}"))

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
            
            # # Active alerts (concise on-screen display)
            # # Show only alert type and primary ID(s) on the frame. Full message is logged to terminal.
            # alert_y = 100
            # for alert in bm.active_alerts:
            #     # alert is expected to be dict: { 'msg': str, 'track_ids': [...], 'type': event_type }
            #     event_type = (alert.get('type') or 'ALERT').upper().replace('_', ' ')
            #     track_ids = alert.get('track_ids', []) if isinstance(alert, dict) else []

            #     if track_ids:
            #         if len(track_ids) == 1:
            #             display_msg = f"{event_type}: ID {track_ids[0]}"
            #         else:
            #             # show up to three IDs to keep overlay compact
            #             display_msg = f"{event_type}: IDs {', '.join(str(t) for t in track_ids[:3])}"
            #     else:
            #         display_msg = f"{event_type}"

            #     # Draw concise alert text
            #     try:
            #         cv2.putText(frame, display_msg, (10, alert_y),
            #                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            #     except Exception:
            #         try:
            #             cv2.putText(frame, display_msg, (10, alert_y),
            #                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
            #         except Exception:
            #             pass

            #     alert_y += 36

            #     # Limit number of displayed alerts to prevent screen overflow
            #     if alert_y > frame_height - 50:
            #         remaining = len(bm.active_alerts) - ((alert_y - 100) // 36)
            #         if remaining > 0:
            #             try:
            #                 cv2.putText(frame, f"... and {remaining} more alerts",
            #                            (10, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
            #             except Exception:
            #                 pass
            #         break
            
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
                logger.info("Quit command received")
                break
            
            # Progress indicator with tracker stats
            if frame_idx % 100 == 0:
                avg_ids_per_person = track_id_stats['total_ids_created'] / max(1, len(track_id_stats['active_ids']))
                logger.info(f"Processed {frame_idx} frames - "
                      f"Active IDs: {len(track_id_stats['active_ids'])}, "
                      f"Total created: {track_id_stats['total_ids_created']}, "
                      f"Avg IDs/person: {avg_ids_per_person:.1f}")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    
    finally:
        # Shutdown pose worker if running
        if pose_worker is not None:
            pose_stop_event.set()
            try:
                pose_worker.stop()
            except Exception:
                pass
        # Clean up resources
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Save pose data to JSON
        if enable_pose:
            with open('pose_data.json', 'w') as f:
                json.dump({str(k): v for k, v in pose_data.items()}, f, indent=4)
            logger.info(f"Saved pose data for {len(pose_data)} tracks to pose_data.json")
        
        # Final summary with comprehensive status
        logger.info("=" * 50)
        logger.info("PROCESSING SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total frames processed: {frame_idx}")
        logger.info(f"Processing errors: {processing_errors}")
        logger.info(f"Output video saved: {output_path}")
        logger.info(f"Security mode: {security_mode}")
        logger.info(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
        logger.info(f"Geofence: {'Active' if geofence_points else 'Inactive'}")
        logger.info(f"Exclusion zones: {'Active' if exclusion_data else 'Inactive'}")
        logger.info(f"Pose detection: {'Enabled' if enable_pose else 'Disabled'}")
        
        # Tracker ID Stability Report
        logger.info("=" * 50)
        logger.info("TRACKER ID STABILITY REPORT")
        logger.info("=" * 50)
        logger.info(f"Total unique IDs created: {track_id_stats['total_ids_created']}")
        logger.info(f"Active IDs at end: {len(track_id_stats['active_ids'])}")
        logger.info(f"Potential ID switches detected: {track_id_stats['id_switches']}")
        
        if track_id_stats['total_ids_created'] > 0:
            # Calculate metrics
            avg_lifespan = sum(
                track_id_stats['id_last_seen'].get(tid, 0) - track_id_stats['id_created_frame'].get(tid, 0)
                for tid in track_id_stats['all_ids_seen']
            ) / track_id_stats['total_ids_created']
            
            logger.info(f"Average ID lifespan: {avg_lifespan:.1f} frames ({avg_lifespan/fps:.1f} seconds)")
            
            # Stability score (lower is better)
            # Ideal: total_ids ≈ max concurrent people
            # Poor: total_ids >> max concurrent people
            max_concurrent = max(len(track_id_stats['active_ids']), 1)
            stability_ratio = track_id_stats['total_ids_created'] / max_concurrent
            logger.info(f"ID stability ratio: {stability_ratio:.2f} (target: ≤1.5, yours: {'GOOD ✓' if stability_ratio <= 1.5 else 'NEEDS TUNING' if stability_ratio <= 3.0 else 'POOR ✗'})")
            
            if stability_ratio > 2.0:
                logger.warning("RECOMMENDATION: Tracker is creating too many IDs!")
                logger.warning("   → Try increasing 'new_track_thresh' to 0.7")
                logger.warning("   → Try increasing 'match_thresh' to 0.75-0.8")
                logger.warning("   → See TRACKER_STABILITY_GUIDE.md for details")
        
        logger.info("=" * 50)
        
        # Get final status from behavior manager
        try:
            final_status = bm.get_comprehensive_status()
            logger.info("Final Detector Status:")
            if 'loitering' in final_status:
                loiter_status = final_status['loitering']
                logger.info(f"- Loitering: {loiter_status['active_loiterers']} active loiterers")
            if 'sudden_movement' in final_status:
                logger.info(f"- Movement detection active")
            logger.info(f"- Total active alerts: {len(bm.active_alerts)}")
        except Exception as e:
            logger.error(f"Error getting final status: {e}")
            
        logger.info("=" * 50)

if __name__ == "__main__":
    main()