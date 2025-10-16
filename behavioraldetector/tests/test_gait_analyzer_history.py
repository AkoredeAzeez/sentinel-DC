import numpy as np
from behavioraldetector.pose_pipeline.gait_analyzer import AdvancedGaitAnalyzer


def make_dummy_keypoints(x_offset=0.0, y_offset=0.0, conf=1.0):
    # create 17 keypoints with x increasing by x_offset and y by y_offset
    k = np.zeros((17, 3), dtype=float)
    for i in range(17):
        k[i, 0] = i * 5.0 + x_offset
        k[i, 1] = i * 2.0 + y_offset
        k[i, 2] = conf
    return k


def test_update_history_and_velocity():
    cfg = {'history_length': 10, 'min_keypoint_confidence': 0.1, 'speed_change_threshold': 2.0}
    ag = AdvancedGaitAnalyzer(cfg)
    tid = 1

    # simulate 6 frames with slow movement, then a fast movement
    for f in range(6):
        k = make_dummy_keypoints(x_offset=f * 1.0)
        ag.update_track_history(tid, k, bbox=(0,0,50,100), frame_num=f)

    # velocities should be populated
    assert tid in ag.velocity_history
    assert len(ag.velocity_history[tid]) >= 1
    v_before = [entry['v'] for entry in ag.velocity_history[tid]]
    assert all(v >= 0.0 for v in v_before)

    # Now simulate a big jump
    k = make_dummy_keypoints(x_offset=50.0)
    ag.update_track_history(tid, k, bbox=(0,0,50,100), frame_num=10)

    # Now detect sprint
    sprint = ag._detect_sudden_sprint(tid, window=5)
    assert isinstance(sprint, bool)


def test_detect_sudden_sprint_false_on_small_movements():
    cfg = {'history_length': 10, 'min_keypoint_confidence': 0.1, 'speed_change_threshold': 3.0}
    ag = AdvancedGaitAnalyzer(cfg)
    tid = 2
    for f in range(8):
        k = make_dummy_keypoints(x_offset=f * 0.5)
        ag.update_track_history(tid, k, bbox=(0,0,50,100), frame_num=f)

    sprint = ag._detect_sudden_sprint(tid, window=5)
    assert sprint is False
