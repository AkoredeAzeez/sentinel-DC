import cv2, yaml
from ultralytics import YOLO
from behavior_detectors import BehaviorManager
from geofence.geofence1 import InteractivePolygonGeofence

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def xyxy_from_box(box):
    return [int(x) for x in box]

def is_person(cls_id):
    return int(cls_id) == 0

def main():
    cfg = load_config()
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
    bm = BehaviorManager(cfg, fps)

    # --- Geofence interactive drawing ---
    geofence = InteractivePolygonGeofence(cfg['input'])
    if not geofence.create_interactively():
        print("Geofence creation cancelled or failed. Exiting.")
        return
    print(f"Geofence points: {geofence.points}")
    # ------------------------------------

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
        # results is list of Results if batch; take first
        detections = []
        
        if not results.boxes: continue

        tracked = []

        for box in results.boxes:  
            x1, y1, x2, y2 = box.xyxy[0].tolist()  # Bounding box
            conf = float(box.conf[0])              # Confidence
            cls = int(box.cls[0])                  # Class ID
            detections.append((x1, y1, x2, y2, conf, cls))
        
            if not box.id: continue

            tracked.append({
                'track_id': int(box.id.item()),
                'tlbr': box.xyxy[0].tolist(),
                'conf': conf,
                'cls': cls
            })

        events = bm.analyze(tracked)

        # simple visualization and console alerts
        for obj in tracked:
            tid = obj['track_id']
            tlbr = obj['tlbr']
            x1,y1,x2,y2 = [int(v) for v in tlbr]
            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)

        # Track active alerts
        if not hasattr(bm, 'active_alerts'):
            bm.active_alerts = []

        # Update active alerts with new events
        for e in events:
            if e['type'] in ['tailgating', 'suspicious_entry', 'group_tailgating']:
                track_ids = e.get('track_ids', [e.get('track_id')] if e.get('track_id') is not None else [])
                msg = ""
                if e['type'] == 'tailgating':
                    msg = f"TAILGATING DETECTED: ID(s) {track_ids}"
                elif e['type'] == 'group_tailgating':
                    msg = f"GROUP TAILGATING: IDs {track_ids}"
                elif e['type'] == 'suspicious_entry':
                    msg = f"SUSPICIOUS ENTRY: ID {track_ids[0] if track_ids else 'Unknown'}"
                
                if track_ids and msg:
                    bm.active_alerts.append((msg, track_ids))
                print("[ALERT]", msg, '-', e.get('description', ''))

        # Remove alerts where all IDs have left the frame
        current_ids = {obj['track_id'] for obj in tracked}
        bm.active_alerts = [alert for alert in bm.active_alerts 
                          if any(tid in current_ids for tid in alert[1])]

        # Display all active alerts
        y_offset = 50
        for msg, _ in bm.active_alerts:
            cv2.putText(frame, msg, (50, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_offset += 30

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

    print(f"Processed {frame_idx} frames")
    print(f"Output video saved to: {output_path}")

if __name__ == "__main__":
    main()
