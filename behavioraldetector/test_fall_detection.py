import json
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer

# Load pose data
with open('pose_data.json', 'r') as f:
    data = json.load(f)

frames = data['1']
print(f'Total frames: {len(frames)}')

# Test with frames 60-100 (around the fall)
test_frames = frames[60:100]  # frames 61-100
print(f'Testing with frames {test_frames[0]["frame_num"]} to {test_frames[-1]["frame_num"]}')

analyzer = AdvancedGaitAnalyzer()
result = analyzer.analyze_gait(1, test_frames)
print('Gait Analysis Result:')
print(f'Category: {result["category"]}')
print(f'Confidence: {result["confidence"]:.3f}')
print(f'Behaviors: {result["behaviors"]}')
print(f'Description: {result["description"]}')
print(f'Fall score: {result["metrics"].get("fall_score", 0):.3f}')
print(f'Stumble score: {result["metrics"].get("stumble_score", 0):.3f}')
print(f'Combined stumble: {result["metrics"].get("combined_stumble_score", 0):.3f}')

# Also test pose analysis on a frame during the fall
fall_frame = None
for frame in test_frames:
    if frame['frame_num'] == 75:  # Around the peak of the fall
        fall_frame = frame
        break

if fall_frame:
    import numpy as np
    keypoints = np.array(fall_frame['keypoints'])
    pose_result = analyzer.analyze_pose(keypoints, fall_frame['frame_num'])
    print(f'\nPose analysis at frame {fall_frame["frame_num"]}:')
    print(f'Category: {pose_result["category"]}')
    print(f'Indicators: {pose_result["indicators"]}')