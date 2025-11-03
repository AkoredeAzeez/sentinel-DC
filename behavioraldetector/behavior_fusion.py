"""
Behavior Fusion Engine (Escalation Aggregator)

Simple, rule-based fusion engine that ingests DetectionEvent-like dicts
and maintains a short sliding window of per-track signals to compute
a 1-10 risk score and emit PRIMUS-style tags.

This is intentionally conservative and rule-driven so it can be reviewed
and tuned quickly. It should be extended later to support ML sequence
models and richer context inputs.
"""
import time
from typing import Dict, List, Any, Optional


DEFAULT_WEIGHTS = {
    # event_type -> weight (positive increases risk)
    'tailgating': 3.0,
    'group_tailgating': 3.5,
    'loitering': 1.5,
    'clustering': 2.0,
    'sudden_movement': 2.0,
    'suspicious_behavior': 2.5,
    'aggressive_behavior': 4.0,
    'person_in_distress': 1.0,
    'stalking_behavior': 3.5,
    'geofence_breach': 2.5,
    'criminal_behavior': 4.5,
    'threatening_formation': 4.0,
}


class FusionEngine:
    """Lightweight fusion engine for stacking detector cues into a risk score.

    Configurable via a simple dict (weights, decay_seconds, score_multiplier).
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        self.weights = cfg.get('weights', DEFAULT_WEIGHTS.copy())
        self.decay_seconds = float(cfg.get('decay_seconds', 10.0))
        # multiplier to convert raw weighted sum into a 1-10 scale
        self.score_multiplier = float(cfg.get('score_multiplier', 1.5))
        # per-track history: track_id -> list of (ts, event_type, confidence)
        self.history: Dict[Any, List[tuple]] = {}
        # mapping thresholds to human labels
        self.labels = cfg.get('labels', None) or [
            (7.0, 'High probability of conflict'),
            (4.0, 'Potential stalking detected'),
            (2.0, 'Escalating loitering pattern'),
            (0.5, 'Suspicious activity observed')
        ]

    def _prune(self, now: float) -> None:
        cutoff = now - self.decay_seconds
        for tid in list(self.history.keys()):
            entries = [e for e in self.history[tid] if e[0] >= cutoff]
            if entries:
                self.history[tid] = entries
            else:
                del self.history[tid]

    def ingest_events(self, events: List[Dict[str, Any]], tracked: List[Dict[str, Any]], frame_idx: int = 0) -> List[Dict[str, Any]]:
        """Ingest events produced by detectors and produce aggregated alerts.

        Args:
            events: list of dict-like DetectionEvent objects (event_type, confidence, track_ids, description)
            tracked: current tracked objects (for optional global scoring)
            frame_idx: current frame index (for logging/audit)

        Returns:
            List of fusion alert dicts: { 'track_ids', 'risk_score', 'label', 'events' }
        """
        now = time.time()
        self._prune(now)

        # Add events into per-track history
        for e in events:
            etype = e.get('type') or e.get('event_type') or ''
            conf = float(e.get('confidence', 1.0)) if e.get('confidence') is not None else 1.0
            tids = e.get('track_ids') or ([e.get('track_id')] if e.get('track_id') is not None else [])
            if not tids:
                # optional: store global events under key None
                tids = [None]
            for tid in tids:
                self.history.setdefault(tid, []).append((now, etype, conf))

        # For each affected track (including global None), compute score and label
        alerts = []
        affected_tids = set(self.history.keys())

        for tid in affected_tids:
            entries = self.history.get(tid, [])
            # weighted sum
            score_raw = 0.0
            event_list = []
            for ts, etype, conf in entries:
                w = float(self.weights.get(etype, 1.0))
                score_raw += w * float(conf)
                event_list.append({'type': etype, 'confidence': conf, 'ts': ts})

            # Normalize to 1-10 approximate scale
            risk_score = min(10.0, score_raw * self.score_multiplier)

            # Map to human label
            label = None
            for thr, lab in self.labels:
                if risk_score >= thr:
                    label = lab
                    break
            if label is None:
                label = 'Suspicious activity'

            alerts.append({
                'track_ids': [] if tid is None else [tid],
                'risk_score': float(risk_score),
                'label': label,
                'events': event_list,
                'frame_idx': frame_idx
            })

        return alerts
