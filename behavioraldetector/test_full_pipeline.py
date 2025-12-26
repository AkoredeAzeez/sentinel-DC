import json
from detectors.pose_detector import PoseAnalysisDetector
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer

# Load pose data
with open('pose_data.json', 'r') as f:
    data = json.load(f)

frames = data['1']
print(f'Total frames: {len(frames)}')

# Test direct gait analysis on the fall frames
gait_analyzer = AdvancedGaitAnalyzer()
fall_frames = frames[60:100]  # frames 63-102
print(f"\nDirect gait analysis on frames {fall_frames[0]['frame_num']} to {fall_frames[-1]['frame_num']}")
gait_result = gait_analyzer.analyze_gait(1, fall_frames)
print(f"Direct gait result: {gait_result['category']} ({gait_result['confidence']:.3f}) - {gait_result['behaviors']}")

# Create mock tracked objects
tracked_objects = []
for frame_data in frames:
    obj = {
        'track_id': 1,
        'bbox': frame_data['bbox'],
        'pose_keypoints': frame_data['keypoints'],
        'cls': 0,
        'conf': 0.9
    }
    tracked_objects.append(obj)

# Test pose detector with full history
config = {'pose': {'history_length': 90, 'confidence_threshold': 0.6}}
timer = type('MockTimer', (), {'get_fps': lambda: 30})()
pose_detector = PoseAnalysisDetector(config, timer)

print("\nProcessing all frames through pose detector...")
pose_events = pose_detector.analyze(tracked_objects)
print(f"Pose detector events: {len(pose_events)}")
for event in pose_events:
    print(f"- {event.event_type}: {event.description} (conf: {event.confidence:.3f})")

fall_detected = any('falling' in event.event_type or 'stumbling' in event.event_type for event in pose_events)
print(f"\nFall detected by pose detector: {fall_detected}")