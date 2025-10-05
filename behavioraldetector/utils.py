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
    
    return msg
