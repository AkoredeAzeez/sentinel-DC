import json
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer

# Load pose data
with open('pose_data.json', 'r') as f:
    data = json.load(f)

frames = data['1']

# Test normal walking frames (before fall, say frames 1-40)
normal_frames = frames[:40]
print(f'Testing normal walking: frames {normal_frames[0]["frame_num"]} to {normal_frames[-1]["frame_num"]}')

analyzer = AdvancedGaitAnalyzer()
result = analyzer.analyze_gait(1, normal_frames)
print('Normal Walking Result:')
print(f'Category: {result["category"]}')
print(f'Confidence: {result["confidence"]:.3f}')
print(f'Behaviors: {result["behaviors"]}')
print(f'Fall score: {result["metrics"].get("fall_score", 0):.3f}')
print(f'Stumble score: {result["metrics"].get("stumble_score", 0):.3f}')