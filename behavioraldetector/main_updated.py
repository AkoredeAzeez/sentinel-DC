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

        for e in events:
            # Improved alert logic for tailgating and related events
            alert_type = e.get('type', '')
            if alert_type == 'tailgating':
                msg = f"TAILGATING DETECTED: ID(s) {e.get('track_ids', e.get('track_id', ''))}"
            elif alert_type == 'group_tailgating':
                msg = f"GROUP TAILGATING: IDs {e.get('track_ids', '')}"
            elif alert_type == 'suspicious_following':
                msg = f"SUSPICIOUS FOLLOWING: IDs {e.get('track_ids', '')}"
            elif alert_type == 'valid_entry':
                msg = f"Valid Entry: ID {e.get('track_id', '')}"
            elif alert_type == 'door_held_open':
                msg = f"Door held open (long occupancy): IDs {e.get('track_ids', '')}"
            else:
                msg = f"{alert_type.upper()}"
            print("[ALERT]", msg, '-', e.get('description', ''))
            # Show alert on frame
            cv2.putText(frame, msg, (50,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)

        cv2.imshow("AHD", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Processed {frame_idx} frames")

if __name__ == "__main__":
    main()
