import cv2, yaml
from ultralytics import YOLO
from behavior_manager import BehaviorManager
from geofence.geofence1 import InteractivePolygonGeofence


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def xyxy_from_box(box):
    return [int(x) for x in box]


def is_person(cls_id):
    return int(cls_id) == 0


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


def scale_geofence_points(points, orig_w, orig_h, base_w=640, base_h=480):
    scaled_points = []
    for x, y in points:
        x_scaled = int(x * orig_w / base_w)
        y_scaled = int(y * orig_h / base_h)
        scaled_points.append((x_scaled, y_scaled))
    return scaled_points


def main():
    cfg = load_config()
    
    # Ask user about doors at the beginning
    has_doors = ask_for_doors()
    
    cap = cv2.VideoCapture(cfg['input'])
    fps = cfg.get('frame_rate_override', 0) or cap.get(cv2.CAP_PROP_FPS) or 30
    
    # Get video properties for output
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create output video writer
    output_path = 'output_detected.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    model = YOLO(cfg['yolo_weights'])
    
    # Initialize BehaviorManager based on door presence
    geofence = None
    if has_doors:
        print("\n--- Setting up door geofence ---")
        # Create geofence interactively
        geofence = InteractivePolygonGeofence(cfg['input'])
        if not geofence.create_interactively():
            print("Geofence creation cancelled or failed.")
            response = input("Continue without geofence? (y/n): ").strip().lower()
            if response not in ['y', 'yes']:
                print("Exiting.")
                return
            geofence = None
        else:
            print(f"Geofence points (original scale): {geofence.points}")
            # Scale from 640x480 base to actual frame size
            geofence.points = scale_geofence_points(geofence.points, frame_width, frame_height, 640, 480)
            print(f"Geofence points (scaled to frame size): {geofence.points}")
        
        # Initialize BehaviorManager with geofence
        if geofence:
            bm = BehaviorManager(
                cfg, 
                fps, 
                mode="assume_first_authorized",
                door_geofence_points=geofence.points,
                frame_width=frame_width,
                frame_height=frame_height
            )
        else:
            bm = BehaviorManager(cfg, fps, frame_width=frame_width, frame_height=frame_height)
        print("BehaviorManager initialized with door monitoring enabled.")
    else:
        # Initialize BehaviorManager without geofence logic
        print("No doors detected - initializing without geofence logic.")
        bm = BehaviorManager(cfg, fps, frame_width=frame_width, frame_height=frame_height)
        print("BehaviorManager initialized for general behavior detection only.")
    
    print(f"\nStarting video processing...")
    print(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
    print(f"Geofence active: {'Yes' if geofence else 'No'}")
    print("Press 'q' to quit\n")


    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        
        results = model.track(
            frame,
            imgsz=640, conf=0.35,
            verbose=False, persist=True,
            tracker="tracker_configs/botsort_modified.yaml"
        )[0]
        
        detections = []
        
        if not results.boxes: 
            # Write frame even if no detections
            out.write(frame)
            cv2.imshow("AHD", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue


        tracked = []


        for box in results.boxes:  
            x1, y1, x2, y2 = box.xyxy[0].tolist()  # Bounding box
            conf = float(box.conf[0])               # Confidence
            cls = int(box.cls[0])                   # Class ID
            detections.append((x1, y1, x2, y2, conf, cls))
        
            if not box.id: continue


            tracked.append({
                'track_id': int(box.id.item()),
                'tlbr': box.xyxy[0].tolist(),
                'conf': conf,
                'cls': cls
            })


        # Run behavior analysis (will automatically adapt based on available detectors)
        events = bm.analyze(tracked)


        # Visualize tracked objects
        for obj in tracked:
            tid = obj['track_id']
            tlbr = obj['tlbr']
            x1, y1, x2, y2 = [int(v) for v in tlbr]
            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


        # Draw geofence if it exists
        if has_doors and geofence:
            frame = bm.get_door_geofence_visualization(frame)


        # Track active alerts
        if not hasattr(bm, 'active_alerts'):
            bm.active_alerts = []


        # Update active alerts with new events
        for e in events:
            track_ids = e.get('track_ids', [e.get('track_id')] if e.get('track_id') is not None else [])
            msg = ""
            
            # Handle different event types
            if e['type'] == 'tailgating':
                msg = f"TAILGATING DETECTED: ID(s) {track_ids}"
            elif e['type'] == 'group_tailgating':
                msg = f"GROUP TAILGATING: IDs {track_ids}"
            elif e['type'] == 'suspicious_entry':
                msg = f"SUSPICIOUS ENTRY: ID {track_ids[0] if track_ids else 'Unknown'}"
            elif e['type'] == 'clustering':
                msg = f"CLUSTERING DETECTED: IDs {track_ids}"
            elif e['type'] == 'loitering':
                msg = f"LOITERING DETECTED: ID {track_ids[0] if track_ids else 'Unknown'}"
            elif e['type'] in ['sudden_movement', 'sudden_acceleration', 'erratic_movement']:
                msg = f"{e['type'].upper().replace('_', ' ')}: ID {track_ids[0] if track_ids else 'Unknown'}"
            
            if track_ids and msg:
                bm.active_alerts.append((msg, track_ids))
            print(f"[ALERT] {msg} - {e.get('description', '')}")


        # Remove alerts where all IDs have left the frame
        current_ids = {obj['track_id'] for obj in tracked}
        bm.active_alerts = [alert for alert in bm.active_alerts 
                          if any(tid in current_ids for tid in alert[1])]


        # Display status information
        status_y = 30
        status_color = (255, 255, 255)  # White text
        
        # Display mode information
        mode_text = "Door Monitoring: ON" if has_doors else "Door Monitoring: OFF"
        cv2.putText(frame, mode_text, (10, status_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        status_y += 25
        
        if geofence:
            cv2.putText(frame, "Geofence: ACTIVE", (10, status_y), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif has_doors:
            cv2.putText(frame, "Geofence: INACTIVE", (10, status_y), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        status_y += 25


        # Display active alerts
        alert_y = 100
        for msg, _ in bm.active_alerts:
            cv2.putText(frame, msg, (10, alert_y), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            alert_y += 30


        # Write the frame to output video
        out.write(frame)
        
        # Display frame
        cv2.imshow("AHD", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    # Release everything
    cap.release()
    out.release()
    cv2.destroyAllWindows()


    print(f"\nProcessing complete!")
    print(f"Processed {frame_idx} frames")
    print(f"Output video saved to: {output_path}")
    print(f"Door monitoring was: {'Enabled' if has_doors else 'Disabled'}")
    print(f"Geofence was: {'Active' if geofence else 'Inactive'}")


if __name__ == "__main__":
    main()
