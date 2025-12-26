import json
import numpy as np

with open('pose_data.json', 'r') as f:
    data = json.load(f)

frames = data['1'][:100]  # first 100 frames
print('Total frames for ID 1:', len(frames))

# Extract key positions
left_ankles = []
right_ankles = []
left_knees = []
right_knees = []
left_hips = []
right_hips = []
frames_nums = []

for frame in frames:
    kpts = frame['keypoints']
    frames_nums.append(frame['frame_num'])
    left_ankles.append(kpts[15][:2])  # x,y
    right_ankles.append(kpts[16][:2])
    left_knees.append(kpts[13][:2])
    right_knees.append(kpts[14][:2])
    left_hips.append(kpts[11][:2])
    right_hips.append(kpts[12][:2])

# Convert to numpy for analysis
left_ankles = np.array(left_ankles)
right_ankles = np.array(right_ankles)
left_knees = np.array(left_knees)
right_knees = np.array(right_knees)
left_hips = np.array(left_hips)
right_hips = np.array(right_hips)

# Calculate movements
def analyze_movement(points, name):
    if len(points) < 2:
        return
    diffs = np.diff(points, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    total_distance = np.sum(distances)
    avg_speed = total_distance / len(diffs) if len(diffs) > 0 else 0
    max_speed = np.max(distances)
    print(f'{name}: total distance {total_distance:.2f}, avg speed {avg_speed:.2f}, max speed {max_speed:.2f}')

print('Frame range:', frames_nums[0], 'to', frames_nums[-1])
analyze_movement(left_ankles, 'Left Ankle')
analyze_movement(right_ankles, 'Right Ankle')
analyze_movement(left_knees, 'Left Knee')
analyze_movement(right_knees, 'Right Knee')
analyze_movement(left_hips, 'Left Hip')
analyze_movement(right_hips, 'Right Hip')

# Check for walking pattern (vertical oscillation)
left_ankle_y = left_ankles[:, 1]
right_ankle_y = right_ankles[:, 1]
left_hip_y = left_hips[:, 1]
right_hip_y = right_hips[:, 1]

print('Left ankle Y range:', np.min(left_ankle_y), 'to', np.max(left_ankle_y))
print('Right ankle Y range:', np.min(right_ankle_y), 'to', np.max(right_ankle_y))
print('Left hip Y range:', np.min(left_hip_y), 'to', np.max(left_hip_y))
print('Right hip Y range:', np.min(right_hip_y), 'to', np.max(right_hip_y))

# Orientation: check shoulder alignment
shoulders = []
for frame in frames:
    kpts = frame['keypoints']
    left_shoulder = kpts[5][:2]
    right_shoulder = kpts[6][:2]
    shoulders.append([left_shoulder, right_shoulder])

shoulders = np.array(shoulders)
shoulder_diffs = shoulders[:, 1] - shoulders[:, 0]  # right - left
avg_shoulder_diff = np.mean(shoulder_diffs, axis=0)
print('Average shoulder offset (right - left):', avg_shoulder_diff)