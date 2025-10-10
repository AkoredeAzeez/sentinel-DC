# Geofence Module

## Overview

This module provides the tools for creating and using polygonal geofences (virtual perimeters). In this application, geofences are used to define specific zones of interest in the video frame, such as doorways or restricted areas.

The `TailgatingDetector` is the main component that uses a geofence to monitor entries and exits through a door.

## Core Components

### `geofence.py` (`__init__.py`)

This file contains the base `Geofence` class, which implements the core logic for a polygonal geofence. Its main responsibilities include:

- Storing the list of points that define the polygon.
- A `point_within` method that uses a ray-casting algorithm to efficiently determine if a given `(x, y)` coordinate is inside the polygon.
- A `draw_geofence` method to visualize the polygon on a video frame.

### `interactive.py`

This file provides the functionality for users to create geofences interactively. 

- **`InteractiveGeofenceCreator`**: This class handles the user interaction loop. It captures mouse clicks on a video frame to collect points and draws the polygon as it is being created. It provides on-screen instructions and handles user input to finalize, reset, or cancel the creation process.
- **`InteractivePolygonGeofence`**: A subclass of `Geofence` that uses the `InteractiveGeofenceCreator` to set its points. This is the main class used by the application to set up geofences at runtime.

### `geofence_manager.py`

This class acts as a high-level manager for handling the door geofence. It simplifies the process of setting up and using a geofence by providing a cleaner interface. Its key functions include:

- Initializing the interactive geofence creation process.
- Storing the created `door_geofence` object.
- Providing helper methods like `check_bbox_geofence_overlap`, which calculates the percentage of a bounding box that is inside the geofence. This is more robust than a simple point check for determining if a person is truly "in" the zone.
