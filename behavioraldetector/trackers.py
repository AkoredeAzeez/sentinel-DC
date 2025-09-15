# wrapper for deep_sort_realtime tracker to keep main code clean
from deep_sort_realtime.deepsort_tracker import DeepSort

class TrackerWrapper:
    def __init__(self, max_age=300):
        # initialize tracker; tune as needed
        self.tracker = DeepSort(max_age=max_age)

    def update(self, detections, frame):
        """
        detections: list of (x1, y1, x2, y2, confidence, class_id)
        returns: list of dicts {track_id, tlbr, confidence}
        """
        converted = []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            # ✅ DeepSORT expects ([x1,y1,x2,y2], conf, class_id)
            converted.append(([x1, y1, x2, y2], conf, cls))

        tracks = self.tracker.update_tracks(converted, frame=frame)

        results = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            tlbr = t.to_tlbr()  # [top,left,bottom,right]
            results.append({
                "track_id": tid,
                "tlbr": tlbr,
                "confidence": t.det_conf
            })
        return results
