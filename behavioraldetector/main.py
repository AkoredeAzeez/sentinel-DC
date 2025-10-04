import cv2, yaml
from ultralytics import YOLO
from behavior_manager import BehaviorManager, load_behavior_cfg
from geofence.interactive import InteractivePolygonGeofence
import numpy as np

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ask_for_doors():
    """Ask user if there are doors in the frame that need geofence detection"""
    while True:
        response = input("\nAre there doors in this video frame that you want to monitor for tailgating? (y/n): ").strip().lower()
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            return False
        else:
            print("Please enter 'y' for yes or 'n' for no.")

def ask_for_security_level():
    """Ask user about desired security level"""
    print("\nSelect security level:")
    print("1. Standard (assume_first_authorized)")
    print("2. Proximity-based (pure_proximity)")  
    print("3. High security (aggressive detection)")
    
    # Map choices to config names and display names
    config_map = {
        '1': ('standard', 'geofence_assume_first'),
        '2': ('proximity', 'geofence_pure_proximity'),
        '3': ('high_security', 'high_security')
    }
    
    while True:
        choice = input("Enter choice (1-3): ").strip()
        if choice in config_map:
            mode, config_name = config_map[choice]
            try:
                return mode, load_behavior_cfg(config_name)
            except Exception as e:
                print(f"Error loading {mode} config: {e}")
                print(f"Please ensure {config_name}_config.yaml exists in the current directory.")
                return None, None
        else:
            print("Please enter 1, 2, or 3.")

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
    
    # Initialize BehaviorManager with selected configuration
    bm = initialize_behavior_manager(behavior_cfg, fps, has_doors, geofence_points, 
                                   frame_width, frame_height, security_mode)
    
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
        print(f"- Loitering time threshold: {loiter_cfg['time_seconds']}s")
        print(f"- Loitering spatial threshold: {loiter_cfg['spatial_spread_px']}px")
    if 'sudden_movement' in behavior_cfg:
        sudden_cfg = behavior_cfg['sudden_movement']
        print(f"- Sudden movement threshold: {sudden_cfg['vel_threshold_px_per_sec']}px/s")
    if 'clustering' in behavior_cfg:
        cluster_cfg = behavior_cfg['clustering']
        print(f"- Clustering group size: {cluster_cfg['group_size']} people")
        print(f"- Clustering radius: {cluster_cfg['radius_px']}px")
    
    print(f"{'='*50}")
    print("Press 'q' to quit processing\n")

    frame_idx = 0
    processing_errors = 0
    max_errors = 10  # Stop if too many errors occur
    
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
                    conf=0.35,
                    verbose=False, 
                    persist=True,
                    tracker="tracker_configs/botsort_modified.yaml",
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
            
            if results.boxes is not None:
                for box in results.boxes:  
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    
                    detections.append((x1, y1, x2, y2, conf, cls))
                    
                    # Only process objects with valid track IDs
                    if box.id is not None:
                        tracked.append({
                            'track_id': int(box.id.item()),
                            'tlbr': [y1, x1, y2, x2],  # Convert to tlbr format for behavior manager
                            'conf': conf,
                            'cls': cls
                        })
            
            # Run behavior analysis (now all detectors are unified)
            try:
                events = bm.analyze(tracked) if tracked else []
            except Exception as e:
                print(f"Behavior analysis error on frame {frame_idx}: {e}")
                processing_errors += 1
                events = []
                if processing_errors > max_errors:
                    print("Too many analysis errors, stopping")
                    break
            
            # Visualize tracked objects
            for obj in tracked:
                tid = obj['track_id']
                y1, x1, y2, x2 = obj['tlbr']  # tlbr format
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{tid}", (x1, y1-6), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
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
            
            bm.reset_active_alerts()
            
            # Process new events (simplified since all events now follow same format)
            for e in events:
                track_ids = e.get('track_ids', [e.get('track_id')] if e.get('track_id') is not None else [])
                msg = ""
                
                # Create appropriate alert messages
                event_type = e['type']
                if event_type == 'tailgating':
                    msg = f"TAILGATING DETECTED: ID(s) {track_ids}"
                elif event_type == 'group_tailgating':
                    msg = f"GROUP TAILGATING: IDs {track_ids}"
                elif event_type == 'suspicious_entry':
                    msg = f"SUSPICIOUS ENTRY: ID {track_ids[0] if track_ids else 'Unknown'}"
                elif event_type == 'clustering':
                    msg = f"CLUSTERING DETECTED: IDs {track_ids}"
                elif event_type == 'loitering':
                    msg = f"LOITERING DETECTED: ID {track_ids[0] if track_ids else 'Unknown'}"
                    # Add enhanced loitering info if available
                    if 'duration' in e:
                        msg += f" (Duration: {e['duration']:.1f}s)"
                    if 'zone_id' in e and e['zone_id'] is not None:
                        msg += f" [Zone {e['zone_id']}]"
                elif event_type in ['sudden_movement', 'sudden_acceleration', 'erratic_movement']:
                    msg = f"{event_type.upper().replace('_', ' ')}: ID {track_ids[0] if track_ids else 'Unknown'}"
                
                if track_ids and msg:
                    bm.add_active_alert((msg, track_ids))
                    print(f"[FRAME {frame_idx}] [ALERT] {msg} - {e.get('description', '')}")
            
            # Remove alerts for tracks no longer in frame
            current_ids = {obj['track_id'] for obj in tracked}
            bm.filter_active_alerts(current_ids)
            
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
            
            # Frame info
            cv2.putText(frame, f"Frame: {frame_idx}, Objects: {len(tracked)}, Detectors: {len(bm.detectors)}", 
                       (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
            status_y += 25
            
            # Active alerts
            alert_y = 100
            for msg, _ in bm.active_alerts:
                # Truncate long messages to fit on screen
                display_msg = msg[:60] + "..." if len(msg) > 60 else msg
                cv2.putText(frame, display_msg, (10, alert_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                alert_y += 30
                
                # Limit number of displayed alerts to prevent screen overflow
                if alert_y > frame_height - 50:
                    remaining = len(bm.active_alerts) - ((alert_y - 100) // 30)
                    if remaining > 0:
                        cv2.putText(frame, f"... and {remaining} more alerts", 
                                   (10, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    break
            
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
            
            # Progress indicator
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    except Exception as e:
        print(f"Unexpected error: {e}")
    
    finally:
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