# Sudden Movement Detector Implementation

## Overview

The `SuddenMovementDetector` identifies individuals who exhibit abrupt changes in their movement. It is effective at flagging rapid acceleration or sudden changes in velocity, which can indicate a security event like a robbery or a chase.

## Core Logic

The detector analyzes the velocity of each tracked person using a comparative, dual-window approach:

1.  **Position History**: The detector maintains a time-ordered list of the `(x, y)` center coordinates for each person.

2.  **Dual-Window Velocity Calculation**: To differentiate between normal and sudden movement, it calculates velocity over two distinct, sliding time windows:
    *   **Normal Window (`normal_window_sec`)**: A longer-term window that establishes a baseline velocity for the individual. This represents their average or "normal" speed and direction.
    *   **Sudden Window (`sudden_window_sec`)**: A very short, recent window that captures the person's immediate velocity.

3.  **Velocity Comparison and Analysis**: The core of the detection logic lies in comparing the velocity vectors from these two windows. The detector calculates the difference in speed (the magnitude of the velocity vectors).

4.  **Detection Conditions**: A sudden movement event is triggered based on two primary conditions:
    *   **From Stationary**: If a person's `normal_speed` was below a `stationary_threshold` and their `sudden_speed` is now significantly above it, the detector flags a "started moving suddenly" event.
    *   **Change in Motion**: If the person was already moving, the detector checks if the change in speed relative to their normal speed is significant. It does this by seeing if the ratio of the speed difference to the normal speed exceeds a `normalized_threshold`.

5.  **Confidence Calculation**: The confidence score is proportional to the magnitude of the velocity change. A more drastic and abrupt change in speed results in a higher confidence score, making it easier to prioritize alerts.

## Key Configuration Parameters

The behavior of this detector is controlled by the `sudden_movement` section in the configuration file.

-   `normal_window_sec`: The time duration (in seconds) used to establish a person's baseline, or normal, velocity.
-   `sudden_window_sec`: The short time duration (in seconds) used to calculate the current velocity to detect abrupt changes.
-   `normalized_threshold`: A multiplier used to determine how significant a speed change must be relative to the person's normal speed to trigger an alert. For example, a threshold of `3.0` means the person must accelerate to three times their previous speed.
-   `stationary_threshold`: The speed (in pixels per second) below which a person is considered to be stationary.
