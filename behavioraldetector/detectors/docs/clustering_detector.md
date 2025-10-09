# Clustering Detector Implementation

## Overview

The `ClusteringDetector` identifies when a group of individuals forms and remains clustered together in close proximity. This is useful for detecting crowd formation or unusual gatherings.

## Core Logic

The detection process follows these steps for each frame:

1.  **Position Extraction**: The detector first extracts the center `(x, y)` coordinate for every tracked person visible in the frame.

2.  **Cluster Finding**: It then performs a proximity-based search. For each person, it counts how many other people are within a configured `radius_px`. If this count meets or exceeds the `group_size` threshold, these individuals are considered a potential cluster.

3.  **Frame Density Analysis**: To catch scenarios where a large number of people are packed into a small space, the detector also performs a frame-wide density check. It calculates the convex hull (the smallest polygon that can contain all points) of all people in the frame. If the ratio of people to this area is high, it flags a high-density cluster. This is effective for identifying crowds that might not fit the radius-based definition but are clearly grouped.

4.  **State Tracking and Stability**: The detector maintains a state for each unique cluster (identified by the track IDs of its members). A `DetectionEvent` is only triggered if a cluster remains stable and is detected continuously for a period defined by `duration_sec`. This prevents false alarms from people who are momentarily close but not actually grouped.

5.  **Dynamic Confidence Calculation**: The confidence score for a clustering event is not static. It is calculated dynamically based on several factors to provide a more meaningful alert:
    *   **Group Size**: Larger groups yield higher confidence.
    *   **Stability**: Clusters that persist for longer are considered more significant.
    *   **Density**: Tightly packed clusters receive a higher confidence score.
    *   **Frame Occupancy**: If the cluster makes up a large percentage of all people in the frame, confidence is boosted.

## Key Configuration Parameters

The behavior of this detector is primarily controlled by the `clustering` section in the configuration file (e.g., `geofence_assume_first_config.yaml`).

-   `group_size`: The minimum number of individuals required to form a cluster.
-   `radius_px`: The maximum distance (in pixels) between two individuals for them to be considered part of the same cluster.
-   `duration_sec`: The minimum time (in seconds) a cluster must persist before an alert is generated.
-   `time_threshold`: The time (in seconds) to keep a cluster's history in memory after it has dispersed.
