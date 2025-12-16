#!/usr/bin/env python3
"""Test script for bbox-based pose clustering detector"""

import numpy as np
from detectors.clustering_detector import ClusteringDetector
from detectors.timer import Timer

def create_mock_pose_keypoints(center_x, center_y, scale=1.0):
    """Create mock COCO pose keypoints for a person"""
    # COCO keypoints: [nose, left_eye, right_eye, left_ear, right_ear,
    #                  left_shoulder, right_shoulder, left_elbow, right_elbow,
    #                  left_wrist, right_wrist, left_hip, right_hip,
    #                  left_knee, right_knee, left_ankle, right_ankle]
    keypoints = []
    base_points = [
        (center_x, center_y - 80),      # nose
        (center_x - 10, center_y - 85), # left_eye
        (center_x + 10, center_y - 85), # right_eye
        (center_x - 20, center_y - 75), # left_ear
        (center_x + 20, center_y - 75), # right_ear
        (center_x - 30, center_y - 40), # left_shoulder
        (center_x + 30, center_y - 40), # right_shoulder
        (center_x - 50, center_y - 10), # left_elbow
        (center_x + 50, center_y - 10), # right_elbow
        (center_x - 60, center_y + 20), # left_wrist
        (center_x + 60, center_y + 20), # right_wrist
        (center_x - 25, center_y + 40), # left_hip
        (center_x + 25, center_y + 40), # right_hip
        (center_x - 30, center_y + 80), # left_knee
        (center_x + 30, center_y + 80), # right_knee
        (center_x - 35, center_y + 120), # left_ankle
        (center_x + 35, center_y + 120), # right_ankle
    ]

    for x, y in base_points:
        keypoints.append([x * scale, y * scale, 0.9])  # [x, y, confidence]

    return keypoints

def test_bbox_based_clustering():
    """Test adaptive behavioral clustering using bbox sizes and pose data for flexible parameters"""
    print("Testing Adaptive Behavioral Clustering Detector...")

    # Create timer and detector
    timer = Timer()
    config = {
        'clustering': {
            'algorithms': ['kmeans'],
            'min_connected_people': 3,
            'joint_pairs': [[5, 6], [11, 12], [5, 11], [6, 12]],
            'adaptive_params': False,
            'min_cluster_size': 2,
            'silhouette_threshold': 0.1,
            'confidence_threshold': 0.5,
            'loitering_velocity_threshold': 10,
            'group_cohesion_threshold': 0.7
        }
    }
    detector = ClusteringDetector(config=config, timer=timer, frame_width=1280, frame_height=720)

    # Create mock tracked objects with pose keypoints
    # Group 1: 4 people very close together (should form a connected cluster based on bbox size)
    # Using bbox height of 120 pixels, so 1/4 height = 30 pixels base threshold
    # Placing people very close so joint distances are within threshold
    tracked_objects = [
        {
            'track_id': 1,
            'tlbr': (200, 200, 250, 320),  # bbox: height = 120
            'cls': 0,  # person
            'keypoints': create_mock_pose_keypoints(225, 260, 1.0)
        },
        {
            'track_id': 2,
            'tlbr': (230, 200, 280, 320),  # bbox: height = 120, very close to person 1
            'cls': 0,
            'keypoints': create_mock_pose_keypoints(255, 260, 1.0)  # very close keypoints
        },
        {
            'track_id': 3,
            'tlbr': (260, 200, 310, 320),  # bbox: height = 120, close to person 2
            'cls': 0,
            'keypoints': create_mock_pose_keypoints(285, 260, 1.0)  # close keypoints
        },
        {
            'track_id': 4,
            'tlbr': (290, 200, 340, 320),  # bbox: height = 120, close to person 3
            'cls': 0,
            'keypoints': create_mock_pose_keypoints(315, 260, 1.0)  # close keypoints
        },
        # Group 2: 2 people far apart (should not form cluster)
        {
            'track_id': 5,
            'tlbr': (600, 200, 650, 320),  # bbox: height = 120
            'cls': 0,
            'keypoints': create_mock_pose_keypoints(625, 260, 1.0)
        },
        {
            'track_id': 6,
            'tlbr': (750, 200, 800, 320),  # bbox: height = 120
            'cls': 0,
            'keypoints': create_mock_pose_keypoints(775, 260, 1.0)
        }
    ]

    # Simulate some track history
    for obj in tracked_objects:
        tid = obj['track_id']
        cx, cy = detector.center_from_tlbr(obj['tlbr'])
        detector.track_histories[tid].append((cx, cy, 0))
        detector.track_histories[tid].append((cx + 1, cy + 1, 1))
        detector.track_histories[tid].append((cx + 2, cy + 2, 2))

    # Test bbox height calculation
    bbox1 = tracked_objects[0]['tlbr']
    bbox2 = tracked_objects[1]['tlbr']
    height1 = bbox1[3] - bbox1[1]  # 320 - 200 = 120
    height2 = bbox2[3] - bbox2[1]  # 320 - 200 = 120
    base_threshold = (height1 + height2) / 8  # (120 + 120) / 8 = 30
    print(f"Bbox heights: {height1}, {height2}")
    print(f"Base distance threshold (1/4 avg height): {base_threshold}")

    # Run analysis
    detections = detector.analyze(tracked_objects)

    print(f"Found {len(detections)} detections")
    for det in detections:
        print(f"  - {det.description} (confidence: {det.confidence:.2f})")

    # Check pose connections - REMOVED: Now integrated into adaptive clustering
    # pose_connections = detector._detect_pose_connections(tracked_objects)
    # print(f"Pose connections detected: {len(pose_connections)}")
    # for conn in pose_connections:
    #     print(f"  - People {conn[0]} and {conn[1]} are connected")

    # Check connected clusters - REMOVED: Now integrated into adaptive clustering  
    # connected_clusters = detector._find_connected_clusters(pose_connections,
    #                                                      [obj['track_id'] for obj in tracked_objects])
    # print(f"Connected clusters: {len(connected_clusters)}")
    # for i, cluster in enumerate(connected_clusters):
    #     print(f"  - Cluster {i+1}: {len(cluster)} people - {cluster}")

    # Check visualization clusters
    print(f"Visualization clusters: {len(detector.current_clusters)}")
    for cluster in detector.current_clusters:
        pattern_type = cluster.get('pattern_type', 'unknown')
        center = cluster.get('center', 'unknown')
        radius = cluster.get('radius', 'unknown')
        size = cluster.get('size', 0)
        print(f"  - {pattern_type} at {center}, radius {radius}, size {size}")

    print("Adaptive Behavioral Clustering test completed!")

if __name__ == "__main__":
    test_bbox_based_clustering()