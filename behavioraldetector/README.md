# Behavioral Detector

## Overview

This application analyzes video streams in real-time to identify specific human behaviors. It uses a YOLO model to track people and a set of modular detectors to analyze their actions.

The system can detect security-related events like tailgating and loitering, as well as general patterns like group clustering and sudden movements. Its configurable and extensible design makes it suitable for a variety of monitoring scenarios.

## Features

- **Modular Detector Architecture**: The system is built around a collection of specialized detectors, each responsible for identifying a specific behavior. This makes it easy to add new detection capabilities.
- **Tailgating Detection**: Monitors user-defined door areas (geofences) to detect unauthorized entries, supporting multiple detection strategies.
- **Loitering Detection**: Identifies individuals who remain within a specific area for an unusual amount of time.
- **Clustering Detection**: Detects the formation of groups or crowds.
- **Sudden Movement Detection**: Alerts on erratic movements, rapid acceleration, or sudden changes in direction.
- **Interactive Geofence Setup**: Users can draw polygonal "geofence" zones directly onto a video frame to define areas of interest, such as doorways.
- **Configurable Security Levels**: Comes with pre-defined configurations (`Standard`, `Proximity`, `High Security`) that tune the sensitivity and parameters of all detectors for different operational needs.

## How to Run

### Prerequisites

- Python 3.8+
- Dependencies listed in `requirements.txt`

### Installation

1.  **Clone the repository.**
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Execution

1.  Navigate to the `behavioraldetector` directory.
2.  Run the main script from your terminal:
    ```bash
    python main.py
    ```
3.  The application will guide you through a setup process:
    - **Door Monitoring**: You will be asked if you want to monitor doors for tailgating.
    - **Security Level**: You will select a security level that matches your environment.
    - **Geofence Creation**: If door monitoring is enabled, a window will appear, allowing you to click and draw a polygon around the door area. Press 'D' to confirm the shape.

The processed video will be saved as `output_detected.mp4` in the `behavioraldetector` directory.

## Core Components

- **`main.py`**: The main entry point for the application. It handles video I/O, user prompts, and orchestrates the overall pipeline.
- **`behavior_manager.py`**: The central hub that initializes and runs all active detectors, aggregating the events they produce.
- **`detectors/`**: This directory contains the individual algorithms for behavior detection. Each detector is a standalone module that analyzes tracking data to find specific patterns.
- **`geofence/`**: This module provides all functionality related to creating, managing, and checking against polygonal geofence zones.
- **`utils.py`**: Contains helper functions for loading configurations and handling user input.

## Configuration

The system's behavior is controlled by several configuration files:

- **`config.yaml`**: Sets the primary input video source and global display settings.
- **`geofence_assume_first_config.yaml`**, **`geofence_pure_proximity_config.yaml`**, **`high_security_config.yaml`**: These files contain the specific parameters for each detector, tuned for different security scenarios. The application loads one of these based on the user's selection at startup.
- **`tracker_configs/botsort_stable_ids.yaml`**: Configures the BoT-SORT tracker used by YOLO to ensure that individuals are tracked with stable and persistent IDs, which is critical for accurate behavioral analysis.
