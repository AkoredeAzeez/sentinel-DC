#!/usr/bin/env python3
"""
Test script for depth estimation integration
"""

import yaml
from detectors.timer import Timer
from detectors.clustering_detector import ClusteringDetector
from detectors.loitering_detector import LoiteringDetector
from detectors.sudden_movement_detector import SuddenMovementDetector

def test_depth_integration():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    timer = Timer()

    print("Testing depth estimation integration...")

    # Test clustering detector with depth
    try:
        clustering_detector = ClusteringDetector(config, timer)
        print(f'✓ Clustering detector initialized')
        print(f'  - Depth enabled: {clustering_detector.depth_enabled}')
        print(f'  - Use distance invariant: {clustering_detector.use_distance_invariant}')
        status = clustering_detector.get_status()
        print(f'  - Status includes depth: {"depth_enabled" in status}')
    except Exception as e:
        print(f'✗ Clustering detector error: {e}')
        return False

    # Test loitering detector with depth
    try:
        loitering_detector = LoiteringDetector(config, timer)
        print(f'✓ Loitering detector initialized')
        print(f'  - Depth enabled: {loitering_detector.depth_enabled}')
        print(f'  - Use real world distances: {loitering_detector.use_real_world_distances}')
    except Exception as e:
        print(f'✗ Loitering detector error: {e}')
        return False

    # Test sudden movement detector with depth
    try:
        sudden_detector = SuddenMovementDetector(config, timer)
        print(f'✓ Sudden movement detector initialized')
        print(f'  - Depth enabled: {sudden_detector.depth_enabled}')
        print(f'  - Use real world velocities: {sudden_detector.use_real_world_velocities}')
    except Exception as e:
        print(f'✗ Sudden movement detector error: {e}')
        return False

    print('✓ All detectors with depth estimation initialized successfully!')
    return True

if __name__ == '__main__':
    test_depth_integration()