# Loitering Detector Implementation

## Overview

The `LoiteringDetector` identifies individuals who remain within a small area for an extended period, distinguishing them from people who are just stationary or actively moving through the scene.

## Core Logic

The detection process is based on analyzing the movement patterns of each individual over time:

1.  **Position History**: For each tracked person, the detector records a history of their `(x, y)` center coordinates over a time window defined by `temporal_threshold_sec`.

2.  **Movement Spread Analysis**: Once enough position data has been collected for an individual, the detector calculates two key metrics:

    - The average position (centroid) of all points in their history.
    - The maximum distance from this average position to any other single point in their history. This value represents the person's "spatial spread" (a measure of how much they have moved around).

3.  **Threshold-Based Detection**: A loitering event is triggered if the calculated spatial spread falls within a specific range:

    - It must be greater than `min_spatial_threshold_px` to distinguish from someone who is completely stationary (e.g., a seated guard).
    - It must be less than `max_spatial_threshold_px`. If the person moves more than this, they are considered to be traversing the scene, not loitering.

4.  **Temporal Persistence**: The condition described above must persist for the duration of `temporal_threshold_sec` before an alert is generated.

5.  **Grace Period**: A `grace_period_sec` is included to make the detection more robust. This allows a person to briefly step out of their loitering area and return without immediately resetting the detection timer.

6.  **Confidence Calculation**: The confidence of a loitering event is inversely proportional to the person's spatial spread. The less the person has moved (while still meeting the minimum threshold), the higher the confidence that they are loitering.

## Key Configuration Parameters

The behavior of this detector is controlled by the `loiter` section in the configuration file.

- `min_spatial_threshold_px`: The minimum movement spread (in pixels) required to be considered loitering. This helps avoid flagging stationary people.
- `max_spatial_threshold_px`: The maximum movement spread (in pixels). If a person moves beyond this radius, they are not considered to be loitering.
- `temporal_threshold_sec`: The minimum time (in seconds) a person must remain within the spatial thresholds to be flagged.
- `grace_period_sec`: The time (in seconds) that a person can leave their loitering zone without resetting the detection timer.
