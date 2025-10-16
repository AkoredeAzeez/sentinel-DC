import json, yaml
from pathlib import Path
from behavior_manager import load_behavior_cfg


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


def dump_event(event, fname="logs/events.json"):
    with open(fname, "a") as f:
        f.write(json.dumps(event) + "\n")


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

def generate_alert_message(e, track_ids):
    msg = ""

    # Extract helpful metadata
    severity = e.get('severity') or e.get('confidence') or 0.0
    pose_type = e.get('pose_type') or e.get('poseType')
    gait_type = e.get('gait_type') or e.get('gaitType')
    indicators = e.get('indicators') or []
    behaviors = e.get('behaviors') or []

    # Helper to format list nicely
    def _fmt_list(items, limit=3):
        if not items:
            return ''
        items = [str(i) for i in items]
        if len(items) <= limit:
            return ', '.join(items)
        return ', '.join(items[:limit]) + ', ...'

    event_type = e.get('type')

    if event_type == 'tailgating':
        msg = f"TAILGATING DETECTED: ID(s) {track_ids}"
    elif event_type == 'group_tailgating':
        msg = f"GROUP TAILGATING: IDs {track_ids}"
    elif event_type == 'suspicious_entry':
        msg = f"SUSPICIOUS ENTRY: ID {track_ids[0] if track_ids else 'Unknown'}"
    elif event_type == 'clustering':
        msg = f"CLUSTERING DETECTED: IDs {track_ids}"
    elif event_type == 'loitering':
        base = f"LOITERING DETECTED: ID {track_ids[0] if track_ids else 'Unknown'}"
        details = []
        if gait_type:
            details.append(f"gait={gait_type}")
        if behaviors:
            details.append(f"behaviors={_fmt_list(behaviors)}")
        if severity:
            details.append(f"score={float(severity):.2f}")
        msg = base + (": " + ", ".join(details) if details else "")
        if 'duration' in e:
            msg += f" (Duration: {e['duration']:.1f}s)"
        if 'zone_id' in e and e['zone_id'] is not None:
            msg += f" [Zone {e['zone_id']}]"
    elif event_type in ['sudden_movement', 'sudden_acceleration', 'erratic_movement']:
        msg = f"{event_type.upper().replace('_', ' ')}: ID {track_ids[0] if track_ids else 'Unknown'}"
        if severity:
            msg += f" (score={float(severity):.2f})"
    elif event_type in ['suspicious_behavior', 'aggressive_behavior', 'person_in_distress', 'abnormal_gait', 'criminal_behavior', 'evasive_behavior']:
        # Use pose/gait metadata to explain why
        base = f"{event_type.upper().replace('_', ' ')}: ID {track_ids[0] if track_ids else 'Unknown'}"
        details = []
        if pose_type:
            details.append(f"pose={pose_type}")
        if indicators:
            details.append(f"indicators={_fmt_list(indicators)}")
        if gait_type:
            details.append(f"gait={gait_type}")
        if behaviors:
            details.append(f"behaviors={_fmt_list(behaviors)}")
        # Include top explanations (behavior/metric/value) for terminal logs
        explanations = e.get('explanations') or e.get('indicator_metrics') or []
        if explanations:
            # Format explanations as b(metric)=value or indicator=value
            expl_strs = []
            for item in explanations:
                try:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        b, metric, val = item
                        expl_strs.append(f"{b}({metric})={float(val):.2f}" if val is not None else f"{b}({metric})=None")
                    elif isinstance(item, (list, tuple)) and len(item) == 2:
                        metric, val = item
                        expl_strs.append(f"{metric}={float(val):.2f}" if val is not None else f"{metric}=None")
                    elif isinstance(item, dict):
                        for k, v in item.items():
                            expl_strs.append(f"{k}={float(v):.2f}" if v is not None else f"{k}=None")
                except Exception:
                    expl_strs.append(str(item))
            if expl_strs:
                details.append(f"evidence={_fmt_list(expl_strs, limit=5)}")
        if severity:
            details.append(f"score={float(severity):.2f}")
        msg = base + (": " + ", ".join(details) if details else "")
    elif event_type in ['group_coordination', 'blocking_behavior', 'threatening_formation', 'stalking_behavior']:
        base = f"GROUP ALERT: IDs {track_ids}"
        details = []
        if behaviors:
            details.append(f"behaviors={_fmt_list(behaviors)}")
        coord = e.get('coordination_score') or e.get('score')
        if coord:
            details.append(f"coord={float(coord):.2f}")
        msg = base + (": " + ", ".join(details) if details else "")
    else:
        # Fallback: include description and confidence
        desc = e.get('description') or ''
        msg = f"{event_type.upper()}: {desc}"
        if severity:
            msg += f" (score={float(severity):.2f})"

    return msg
