import cv2, yaml, time
from ultralytics import YOLO
from trackers import TrackerWrapper
from behavior_detectors import BehaviorManager
from utils import dump_event
import numpy as np

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def xyxy_from_box(box):
    # box: ultralytics format [x1,y1,x2,y2]
    return [int(x) for x in box]

def is_person(cls_id):
    # COCO person class is 0 for ultralytics models
    return int(cls_id) == 0

def main():
    cfg = load_config()
    cap = cv2.VideoCapture(cfg['input'])
    fps = cfg.get('frame_rate_override', 0) or cap.get(cv2.CAP_PROP_FPS) or 30
    model = YOLO(cfg['yolo_weights'])
    tracker = TrackerWrapper()
    bm = BehaviorManager(cfg, fps)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        results = model.predict(frame, imgsz=640, conf=0.35, verbose=False)
        # results is list of Results if batch; take first
        detections = []
        results = model(frame)  # Run YOLOv8

        for r in results[0].boxes:  
            x1, y1, x2, y2 = r.xyxy[0].tolist()  # Bounding box
            conf = float(r.conf[0])              # Confidence
            cls = int(r.cls[0])                  # Class ID
            detections.append((x1, y1, x2, y2, conf, cls))
            
        tracked = tracker.update(detections, frame=frame)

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
            print("[ALERT]", e)
            # optionally write the event onto frame
            cv2.putText(frame, f"{e['type']}", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255),2)

        cv2.imshow("AHD", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
