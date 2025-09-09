import numpy as np
from collections import deque, defaultdict
from utils import now_ts, dump_event

class BehaviorManager:
    def __init__(self, cfg, fps):
        self.cfg = cfg
        self.fps = fps
        self.positions = defaultdict(lambda: deque(maxlen=300))  # list of (x_center,y_center,ts)
        self.last_velocity = {}
        self.loiter_flags = set()
        self.clustering_state = {}  # track groupings start times
        self.tailgate_buffer = deque()  # store (track_id, ts, x,y)

    def center_from_tlbr(self, tlbr):
        # tlbr assumed [top,left,bottom,right] or [y1,x1,y2,x2]
        y1,x1,y2,x2 = tlbr
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        return cx, cy

    def update_tracks(self, tracked_objs):
        ts = now_ts()
        for obj in tracked_objs:
            tid = obj["track_id"]
            tlbr = obj["tlbr"]
            cx, cy = self.center_from_tlbr(tlbr)
            self.positions[tid].append((cx, cy, ts))

    # LOITERING
    def check_loitering(self, tid):
        history = self.positions[tid]
        if len(history) < 2: return False
        duration = history[-1][2] - history[0][2]
        if duration < self.cfg['loiter']['time_seconds']:
            return False
        coords = np.array([[p[0],p[1]] for p in history])
        spread = np.linalg.norm(coords.max(axis=0) - coords.min(axis=0))
        if spread < self.cfg['loiter']['spatial_spread_px']:
            return True
        return False

    # SUDDEN MOVEMENT
    def check_sudden(self, tid):
        h = self.positions[tid]
        if len(h) < 3: return False
        # compute velocity between last two frames
        x1,y1,t1 = h[-2]
        x2,y2,t2 = h[-1]
        dt = max(1e-6, t2 - t1)
        speed = np.hypot(x2-x1, y2-y1) / dt  # px/sec
        last = self.last_velocity.get(tid, 0.0)
        self.last_velocity[tid] = speed
        if speed > self.cfg['sudden_movement']['vel_threshold_px_per_sec'] and last < speed * 0.6:
            return True
        return False

    # TAILGATING (simple rule-based)
    def register_entry_line(self, tid):
        # For any crossing events, store them in buffer with ts
        ts = now_ts()
        # add to buffer; cleanup old
        self.tailgate_buffer.append((tid, ts))
        window = self.cfg['tailgating']['time_window_sec']
        while self.tailgate_buffer and (ts - self.tailgate_buffer[0][1] > window):
            self.tailgate_buffer.popleft()
        # if another different id present in buffer -> possible tailgate
        tids = {x[0] for x in self.tailgate_buffer}
        if len(tids) >= 2:
            return True, list(tids)
        return False, []

    # CLUSTERING
    def check_clustering(self):
        # check all current positions for groups within radius
        pts = []
        tids = []
        ts = now_ts()
        for tid, hist in self.positions.items():
            if not hist: continue
            x,y,_ = hist[-1]
            pts.append((x,y))
            tids.append(tid)
        if len(pts) < self.cfg['clustering']['group_size']:
            return None
        pts = np.array(pts)
        n = len(pts)
        groups = []
        used = set()
        for i in range(n):
            if tids[i] in used: continue
            dists = np.linalg.norm(pts - pts[i], axis=1)
            close_idx = np.where(dists <= self.cfg['clustering']['radius_px'])[0]
            if len(close_idx) >= self.cfg['clustering']['group_size']:
                group = [tids[j] for j in close_idx]
                groups.append(group)
                used.update(group)
        # return groups, and handle duration (ensure they persist for configured duration)
        events = []
        for g in groups:
            key = tuple(sorted(g))
            if key not in self.clustering_state:
                self.clustering_state[key] = ts
            else:
                if ts - self.clustering_state[key] >= self.cfg['clustering']['duration_sec']:
                    events.append(g)
        # cleanup groups that dispersed
        old_keys = list(self.clustering_state.keys())
        for k in old_keys:
            if not any(set(k).issubset(set(g)) for g in groups):
                del self.clustering_state[k]
        return events

    # main check - returns list of event dicts
    def analyze(self, tracked_objs):
        self.update_tracks(tracked_objs)
        events = []
        for obj in tracked_objs:
            tid = obj["track_id"]

            if self.check_loitering(tid) and tid not in self.loiter_flags:
                ev = {"type": "loitering", "track_id": tid, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)
                self.loiter_flags.add(tid)

            if self.check_sudden(tid):
                ev = {"type": "sudden_movement", "track_id": tid, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)

        # clustering
        cluster_events = self.check_clustering()
        if cluster_events:
            for g in cluster_events:
                ev = {"type": "clustering", "members": g, "ts": now_ts()}
                dump_event(ev)
                events.append(ev)

        # tailgating handled externally when line crossing occurs (example below)
        return events
