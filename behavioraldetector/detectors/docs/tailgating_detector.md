# Tailgating Detector Implementation

## Overview

The `TailgatingDetector` identifies unauthorized access through a monitored doorway or entry point. It uses a geofence to define the sensitive area and analyzes the flow of people moving through it.

## Core Logic

The detector's logic is centered around tracking individuals as they interact with the door geofence.

1.  **Geofence Monitoring**: The detector continuously checks which tracked individuals are inside the geofence. For improved accuracy, it uses a `check_bbox_geofence_overlap` method, which requires a significant portion of a person's bounding box to be inside the zone. This prevents false triggers from people merely passing by the edge of the geofence.

2.  **Individual State Tracking**: It maintains a detailed state for each person, tracking metrics such as:
    *   The frame number when they first entered the geofence.
    *   Their current velocity and direction of movement.
    *   Whether they are considered authorized to enter.

3.  **Configurable Detection Modes**: The detector can operate in one of two modes, selected by the user at startup based on the desired security level:

    *   **`assume_first_authorized`**: This mode operates like a simple access control system. When the geofence, previously empty, becomes occupied, the first person to enter is automatically marked as a `VALID_ENTRY`. Any other person who enters while the geofence is still occupied is flagged for `TAILGATING`. The entire system state resets once the geofence becomes empty again, ready for the next entry.

    *   **`pure_proximity`**: This mode does not make any assumptions about authorization. Instead, it focuses on identifying inherently suspicious entry patterns. It triggers alerts for:
        *   `GROUP_TAILGATING`: When three or more people enter the geofence in a tight, clustered formation.
        *   `SUSPICIOUS_FOLLOWING`: When two individuals enter the geofence with a very small time gap between them.

4.  **Door Held Open Detection**: Operating independently of the two modes above, this feature monitors the overall state of the geofence. If the area remains continuously occupied by one or more people for longer than the `door_open_timeout` threshold, it generates a `DOOR_HELD_OPEN` event. This is useful for identifying situations where a door is propped open.

## Key Configuration Parameters

The behavior of this detector is controlled by the `tailgating` section in the configuration file.

-   `distance_threshold`: The maximum distance (in pixels) between individuals to be considered part of a group in proximity-based checks.
-   `time_threshold`: The time gap (in seconds) between entries that is considered suspicious.
-   `door_open_timeout`: The maximum time (in seconds) the geofence can be continuously occupied before a "door held open" alert is triggered.
-   `suspicious_gap`: The time gap (in seconds) for the `SUSPICIOUS_FOLLOWING` event in `pure_proximity` mode.
