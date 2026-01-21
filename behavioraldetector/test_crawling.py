import json
import numpy as np
from pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer

# Load pose data
with open('pose_data.json', 'r') as f:
    pose_data = json.load(f)

# Initialize analyzer
analyzer = AdvancedGaitAnalyzer()

# Test crawling detection on a few frames
test_frames = ['1']

for frame_key in test_frames:
    if frame_key in pose_data:
        keypoints_list = pose_data[frame_key]
        if keypoints_list:
            # Take the first pose
            pose = keypoints_list[0]
            k = np.array(pose['keypoints'][:17])  # Take first 17 keypoints

            # Test the function
            result = analyzer._detect_body_orientation_state(k)
            print(f"Frame {frame_key}: Detected state - {result}")

            # Also print some key positions for debugging
            if result:
                shoulders = (k[5][:2] + k[6][:2]) / 2
                hips = (k[11][:2] + k[12][:2]) / 2
                wrists = (k[9][:2] + k[10][:2]) / 2
                knees = (k[13][:2] + k[14][:2]) / 2
                torso_y = (shoulders[1] + hips[1]) / 2
                print(f"  Shoulders Y: {shoulders[1]:.1f}, Hips Y: {hips[1]:.1f}, Wrists Y: {wrists[1]:.1f}, Knees Y: {knees[1]:.1f}")
                print(f"  Torso Y: {torso_y:.1f}, Hands below torso: {wrists[1] > torso_y + 50}, Knees below: {knees[1] > torso_y + 50}")

# Now test with a mock crawling pose
print("\n--- Testing with mock crawling pose ---")
# Create a mock crawling pose: horizontal spine, hands and knees below torso
# Take the standing pose and modify it to crawling
k_standing = np.array(pose['keypoints'][:17])
# Make spine horizontal: move shoulders to same Y as hips
k_crawling = k_standing.copy()
hips_y = (k_standing[11,1] + k_standing[12,1]) / 2
k_crawling[5,1] = hips_y  # left shoulder Y
k_crawling[6,1] = hips_y  # right shoulder Y
# Move wrists below torso
torso_y = hips_y
k_crawling[9,1] = torso_y + 60  # left wrist below
k_crawling[10,1] = torso_y + 60  # right wrist below
# Move knees below
k_crawling[13,1] = torso_y + 60  # left knee
k_crawling[14,1] = torso_y + 60  # right knee
# Bend elbows: move elbows up a bit
k_crawling[7,1] = torso_y + 20  # left elbow
k_crawling[8,1] = torso_y + 20  # right elbow

result_crawl = analyzer._detect_body_orientation_state(k_crawling)
print(f"Mock crawling pose: Detected state - {result_crawl}")

if result_crawl:
    shoulders = (k_crawling[5][:2] + k_crawling[6][:2]) / 2
    hips = (k_crawling[11][:2] + k_crawling[12][:2]) / 2
    wrists = (k_crawling[9][:2] + k_crawling[10][:2]) / 2
    knees = (k_crawling[13][:2] + k_crawling[14][:2]) / 2
    torso_y = (shoulders[1] + hips[1]) / 2
    print(f"  Shoulders Y: {shoulders[1]:.1f}, Hips Y: {hips[1]:.1f}, Wrists Y: {wrists[1]:.1f}, Knees Y: {knees[1]:.1f}")
    print(f"  Torso Y: {torso_y:.1f}, Hands below torso: {wrists[1] > torso_y + 50}, Knees below: {knees[1] > torso_y + 50}")