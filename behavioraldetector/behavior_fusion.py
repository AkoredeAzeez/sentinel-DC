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
import math
import logging
from typing import Dict, List, Any, Optional, Tuple
from alert_manager import AlertManager


# Gait-to-Behavior mapping for simplified gait parsing
# Maps detected gait patterns to behavior keys and risk scores
GAIT_TO_BEHAVIOR_MAP = {
    # Suspicious Gaits
    'stop_start': {'behavior_key': 'loitering', 'score': 1.5},
    'erratic_path': {'behavior_key': 'evasive_movement', 'score': 2.0},
    'zigzag_path': {'behavior_key': 'evasive_movement', 'score': 2.5},
    'wide_legged_stiff': {'behavior_key': 'concealment', 'score': 3.0},
    'hesitant_steps': {'behavior_key': 'loitering', 'score': 2.0},

    # Criminal / Evasive Gaits
    'stalking_gait': {'behavior_key': 'stalking', 'score': 7.0},
    'loop_gait': {'behavior_key': 'loitering', 'score': 4.0},
    'tight_group_gait': {'behavior_key': 'cluster', 'score': 5.0},
    'sneak_gait': {'behavior_key': 'access_attempt', 'score': 6.0},

    # Emergency Gaits
    'stumbling_unstable': {'behavior_key': 'medical_distress', 'score': 5.0},
    'running_glancing_back': {'behavior_key': 'panic_escape', 'score': 4.0},
    'sudden_sprint': {'behavior_key': 'theft_flight', 'score': 6.0}
}

# Default weights removed: consumers must supply weights via config if needed.
# Keeping an empty dict avoids implicit scoring from hard-coded defaults.
DEFAULT_WEIGHTS: Dict[str, float] = {}

# Micro-gait -> (Category, base_score) mapping
# We include multiple synonyms observed in analyzer metadata to improve robustness.
MICRO_GAIT_SCORES: Dict[str, Tuple[str, int]] = {
    # Category A (Suspicious)
    'stop_start': ('A', 1),
    'stop-start': ('A', 1),
    'erratic_path': ('A', 2),
    'zigzag': ('A', 2),
    'wide_legged': ('A', 2),
    'wide-legged': ('A', 2),
    'stiff_steps': ('A', 2),
    'hesitant': ('A', 1),
    'camera_avoidance': ('A', 2),

    # Category B (Criminal / Evasive)
    'stalking': ('B', 4),
    'stalking_pattern': ('B', 4),
    'loop': ('B', 3),
    'loop_gait': ('B', 3),
    'tight_formation': ('B', 4),
    'tight_coordinated_formation': ('B', 4),
    'sneak': ('B', 3),
    'sneak_gait': ('B', 3),
    'decoy': ('B', 4),
    'decoy_gait': ('B', 4),

    # Category C (Emergency)
    'stumbling': ('C', 2),
    'unstable': ('C', 2),
    'running_glancing_back': ('C', 3),
    'running-glancing-back': ('C', 3),
    'sudden_sprint': ('C', 4),
    'sudden-sprint': ('C', 4),
    'dragging': ('C', 5),
    'dragging_gait': ('C', 5),
}

# Maximum possible category scores used for probability calculation (configurable)
DEFAULT_CATEGORY_MAX = {'A': 10.0, 'B': 20.0, 'C': 16.0}


class FusionEngine:
    """Lightweight fusion engine for stacking detector cues into a risk score.

    Configurable via a simple dict (weights, decay_seconds, score_multiplier).
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        self.weights = cfg.get('weights', DEFAULT_WEIGHTS.copy())
        # Rolling window (seconds) to keep events for scoring
        self.window_seconds = float(cfg.get('window_seconds', 60.0))
        # half-life seconds: decay to 50% every half_life seconds
        self.decay_half_life = float(cfg.get('decay_half_life', 30.0))
        # multiplier to convert raw weighted sum into a 1-10 scale
        self.score_multiplier = float(cfg.get('score_multiplier', 1.5))
        # per-track history: track_id -> list of (ts, event_type, confidence, metadata)
        self.history: Dict[Any, List[tuple]] = {}
        # mapping thresholds to human labels (descending order)
        self.labels = cfg.get('labels', None) or [
            (7.0, 'High probability of conflict'),
            (4.0, 'Potential stalking detected'),
            (2.0, 'Escalating loitering pattern'),
            (0.5, 'Suspicious activity observed')
        ]
        # Category maximums (for probability denominator)
        self.category_max = cfg.get('category_max', DEFAULT_CATEGORY_MAX.copy())
        # Minimum detections required in the window to issue an alert
        self.min_detections_for_alert = int(cfg.get('min_detections_for_alert', 2))
        # Contextual multiplier applied when multiple categories are active (configurable)
        self.contextual_multiplier = float(cfg.get('contextual_multiplier', 1.5))
        # Human-readable formatting options
        self.formatted_border = cfg.get('formatted_border', '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━')
        # How long (seconds) to consider a detection "recent" for contextual checks
        self.recent_window_seconds = float(cfg.get('recent_window_seconds', 5.0))
        
        # Initialize centralized AlertManager
        self.alert_manager = AlertManager(logger=logging.getLogger(__name__))


    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        for tid in list(self.history.keys()):
            entries = [e for e in self.history[tid] if e[0] >= cutoff]
            if entries:
                self.history[tid] = entries
            else:
                del self.history[tid]

    def _safe_num(self, v: Any, default: float = 0.0) -> float:
        """Convert input to float safely, returning default on failure or None."""
        try:
            if v is None:
                return default
            return float(v)
        except Exception:
            return default

    def process_gait_event(self, gait_type: str, track_id: int, metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Process a gait event using GAIT_TO_BEHAVIOR_MAP and generate alerts via AlertManager.
        
        Args:
            gait_type: The detected gait pattern type
            track_id: The tracked object identifier
            metadata: Optional metadata for additional context
            
        Returns:
            Alert message if generated, None otherwise
        """
        # Look up the gait in the mapping
        gait_mapping = GAIT_TO_BEHAVIOR_MAP.get(gait_type)
        
        if gait_mapping:
            behavior_key = gait_mapping['behavior_key']
            score = gait_mapping['score']
            
            # Use AlertManager to generate the alert
            return self.alert_manager.generate_alert(
                track_id=track_id,
                behavior_key=behavior_key,
                risk_score=score,
                metadata=metadata
            )
        else:
            # Unknown gait type - log at debug level
            logging.getLogger(__name__).debug(
                f"Unknown gait type '{gait_type}' for track_id {track_id}"
            )
            return None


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
            metadata = e.get('metadata', {}) or {}
            for tid in tids:
                # store timestamp, event type, confidence and metadata for later micro-gait extraction
                self.history.setdefault(tid, []).append((now, etype, conf, metadata))

        # For each affected track (including global None), compute score and label
        alerts = []
        affected_tids = set(self.history.keys())

        for tid in affected_tids:
            entries = self.history.get(tid, [])

            # Build micro-gait scoreboard per category using decay
            category_totals: Dict[str, float] = {'A': 0.0, 'B': 0.0, 'C': 0.0}
            event_list = []
            detection_count = 0

            for ts, etype, conf, metadata in entries:
                age = max(0.0, now - ts)
                # decay multiplier using half-life formula
                decay_multiplier = math.pow(0.5, (age / max(1e-6, self.decay_half_life)))

                # default fallback - treat the whole event_type as a single micro-gait
                micro_gaits = []
                # Prefer detailed micro-gait info from metadata if present
                if isinstance(metadata, dict):
                    # metadata may include 'behaviors' (list) or 'gait_type'
                    behaviors = metadata.get('behaviors') or metadata.get('behavior') or []
                    if isinstance(behaviors, str):
                        behaviors = [behaviors]
                    if isinstance(behaviors, list) and behaviors:
                        micro_gaits.extend([b for b in behaviors if isinstance(b, str)])
                    # also include gait_type name
                    gt = metadata.get('gait_type') or metadata.get('pose_type')
                    if isinstance(gt, str):
                        micro_gaits.append(gt)

                # if still empty, fallback to the event type string
                if not micro_gaits and isinstance(etype, str) and etype:
                    micro_gaits = [etype]

                for mg in micro_gaits:
                    key = mg.lower().replace(' ', '_')
                    mapping = MICRO_GAIT_SCORES.get(key)
                    if mapping:
                        cat, base = mapping
                        # weighted by event confidence and decay
                        added = float(base) * float(conf) * decay_multiplier
                        category_totals[cat] = category_totals.get(cat, 0.0) + added
                        detection_count += 1
                        event_list.append({'micro_gait': mg, 'category': cat, 'base': base, 'confidence': conf, 'ts': ts, 'age': age, 'decay_mult': decay_multiplier})
                    else:
                        # Unknown micro-gait -> treat conservatively as low suspicious weight
                        event_list.append({'micro_gait': mg, 'category': None, 'base': None, 'confidence': conf, 'ts': ts})

            # If fewer than required detections, skip producing a threat alert for this track
            if detection_count < self.min_detections_for_alert:
                # Still produce low-level aggregated alert using existing weighted approach
                # fallback: compute a raw weighted risk_score using DEFAULT_WEIGHTS behavior
                score_raw = 0.0
                fallback_events = []
                for ts, etype, conf, metadata in entries:
                    w = float(self.weights.get(etype, 1.0))
                    score_raw += w * float(conf) * math.pow(0.5, ((now - ts) / max(1e-6, self.decay_half_life)))
                    fallback_events.append({'type': etype, 'confidence': conf, 'ts': ts})

                risk_score = min(10.0, score_raw * self.score_multiplier)
                label = None
                for thr, lab in self.labels:
                    if risk_score >= thr:
                        label = lab
                        break
                if label is None:
                    label = 'No significant threat'

                alerts.append({'track_ids': [] if tid is None else [tid], 'risk_score': float(risk_score), 'label': label, 'events': fallback_events, 'frame_idx': frame_idx})
                # Also add a minimal formatted report indicating insufficient confirmations
                formatted = {
                    'track_id': None if tid is None else tid,
                    'timestamp': now,
                    'detected_micro_gaits': event_list,
                    'category_totals': category_totals,
                    'note': f'Insufficient confirmations ({detection_count} detections), no elevated alert issued'
                }

                # Build a human-readable formatted alert string per requested format
                lines = []
                lines.append('🚨 THREAT ALERT')
                lines.append(self.formatted_border)
                lines.append('Detected Gaits:')
                for e in event_list:
                    mg = e.get('micro_gait') or 'unknown'
                    cat = e.get('category') or '-'
                    base = e.get('base')
                    conf = e.get('confidence', 1.0)
                    decay = e.get('decay_mult', 1.0)
                    score_display = (float(base) * conf * decay) if base is not None else float(conf)
                    lines.append(f"  • {mg} detected (Category: {cat}, Score: {score_display:.2f})")
                lines.append('')
                lines.append('Group Threat Assessment:')
                for k in ['A', 'B', 'C']:
                    v = self._safe_num(category_totals.get(k, 0.0))
                    m = self._safe_num(self.category_max.get(k, 0.0))
                    lines.append(f"  Category {k}: {v:.2f}/{m:.2f}")
                overall_max = sum(self._safe_num(x) for x in self.category_max.values())
                total_score = sum(self._safe_num(x) for x in category_totals.values())
                pct = (total_score / overall_max) * 100.0 if overall_max > 0 else 0.0
                lines.append('')
                lines.append(f"Overall Threat Level: {total_score:.2f}/{overall_max:.2f}")
                lines.append(f"Probability: {pct:.1f}%")
                lines.append(f"Recommended Action: { 'Monitor - Continue observation' }")
                lines.append(self.formatted_border)
                formatted_alert_str = '\n'.join(lines)

                # Include risk_score/label/track_ids so downstream consumers can safely format messages
                alerts.append({
                    'track_ids': [] if tid is None else [tid],
                    'risk_score': float(risk_score),
                    'label': label,
                    'events': fallback_events,
                    'threat_report': formatted,
                    'formatted_alert': formatted_alert_str,
                    'frame_idx': frame_idx
                })
                continue

            # Contextual modifier: if multiple categories have non-zero totals within a short time span (e.g., last 5s), boost by 1.5x
            recent_window = now - self.recent_window_seconds
            recent_cats = set()
            for e in event_list:
                if e.get('ts', 0) >= recent_window and e.get('category'):
                    recent_cats.add(e.get('category'))
            contextual_multiplier = float(self.contextual_multiplier) if len(recent_cats) >= 2 else 1.0

            # Compute per-category and overall scores
            category_scores = {k: float(self._safe_num(v)) * contextual_multiplier for k, v in category_totals.items()}
            total_score = sum(self._safe_num(v) for v in category_scores.values())

            # Compute normalized risk score 0-10 using score_multiplier
            risk_score = min(10.0, float(total_score) * self.score_multiplier)

            # Map to human label
            label = None
            for thr, lab in self.labels:
                if risk_score >= thr:
                    label = lab
                    break
            if label is None:
                label = 'Suspicious activity'

            # Build formatted threat report per requested format
            cat_max = self.category_max
            cat_formatted = {
                'A': (self._safe_num(category_scores.get('A', 0.0)), self._safe_num(cat_max.get('A', 0.0))),
                'B': (self._safe_num(category_scores.get('B', 0.0)), self._safe_num(cat_max.get('B', 0.0))),
                'C': (self._safe_num(category_scores.get('C', 0.0)), self._safe_num(cat_max.get('C', 0.0))),
            }

            overall_max = sum(self._safe_num(x) for x in cat_max.values())
            overall_pct = (total_score / overall_max) * 100.0 if overall_max > 0 else 0.0

            recommended_action = 'Monitor - Continue observation'
            if overall_pct >= 86.0:
                recommended_action = 'Critical - Emergency intervention required'
            elif overall_pct >= 61.0:
                recommended_action = 'High - Dispatch immediate response'
            elif overall_pct >= 36.0:
                recommended_action = 'Moderate - Alert security personnel'
            elif overall_pct >= 16.0:
                recommended_action = 'Low - Continue monitoring'

            formatted = {
                'track_id': None if tid is None else tid,
                'timestamp': now,
                'detected_micro_gaits': event_list,
                'category_totals': cat_formatted,
                'overall': (total_score, overall_max),
                'probability_percent': overall_pct,
                'recommended_action': recommended_action,
                'calculation_str': f"({total_score:.2f}/{overall_max:.2f})"
            }
            # Build pretty formatted alert string
            lines = []
            lines.append('🚨 THREAT ALERT')
            lines.append(self.formatted_border)
            lines.append('Detected Gaits:')
            for e in event_list:
                mg = e.get('micro_gait') or 'unknown'
                cat = e.get('category') or '-'
                base = e.get('base')
                conf = e.get('confidence', 1.0)
                decay = e.get('decay_mult', 1.0)
                score_display = (float(base) * conf * decay) if base is not None else float(conf)
                lines.append(f"  • {mg} detected (Category: {cat}, Score: {score_display:.2f})")
            lines.append('')
            lines.append('Group Threat Assessment:')
            for k in ['A', 'B', 'C']:
                v, m = cat_formatted.get(k, (0.0, 0.0))
                lines.append(f"  Category {k} (Suspicious/Criminal/Emergency): {v:.2f}/{m:.2f}")
            lines.append('')
            lines.append(f"Overall Threat Level: {total_score:.2f}/{overall_max:.2f}")
            lines.append(f"Probability: {overall_pct:.1f}%")
            lines.append(f"Recommended Action: {recommended_action}")
            lines.append(self.formatted_border)
            formatted_alert_str = '\n'.join(lines)

            alerts.append({
                'track_ids': [] if tid is None else [tid],
                'risk_score': float(risk_score),
                'label': label,
                'events': event_list,
                'threat_report': formatted,
                'formatted_alert': formatted_alert_str,
                'frame_idx': frame_idx
            })

        return alerts
