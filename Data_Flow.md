```mermaid
graph TD
    %% Styling
    classDef config fill:#f9f,stroke:#333,stroke-width:2px,color:#000;
    classDef process fill:#e1f5fe,stroke:#0277bd,stroke-width:2px,color:#000;
    classDef decision fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,color:#000;
    classDef storage fill:#e0e0e0,stroke:#333,stroke-width:1px,stroke-dasharray: 5 5,color:#000;
    classDef external fill:#dcedc8,stroke:#558b2f,stroke-width:2px,color:#000;

    %% --- INITIALIZATION PHASE ---
    subgraph Init [Initialization Phase]
        Start((Start)) --> LoadConfig[Load config.yaml]
        LoadConfig --> LoadModels[Load YOLO Weights & Re-ID Models]
        LoadConfig --> InitMgr[Initialize Managers]

        subgraph Managers
            GeoMgr[Geofence Manager]
            AlertMgr[Alert Manager]
            BehavMgr[Behavior Manager]
        end

        InitMgr --> GeoMgr
        InitMgr --> AlertMgr
        InitMgr --> BehavMgr

        LoadRules[Load Prohibited Objects List] --> BehavMgr
        LoadZones[Load Zone Polygons] --> GeoMgr
    end

    %% --- MAIN LOOP ---
    subgraph MainLoop ["Live Inference Loop (live_inference.py / main.py)"]
        StreamInput[Video Stream / Webcam] --> PreProcess[Frame Pre-processing]
        PreProcess --> ObjDetect["Object Detection (YOLOv8)"]

        ObjDetect -->|BBoxes & Classes| Tracker["Object Tracking (BotSort/ByteTrack)"]
        Tracker -->|Track IDs & Trajectories| DataAssoc[Data Association]
    end

    %% --- ANALYSIS PIPELINES ---
    subgraph Analysis [Behavioral & Feature Analysis]
        DataAssoc --> ParallelProcess{Parallel Analysis}

        %% Branch 1: Spatial/Geofence
        ParallelProcess -->|Location Data| GeoCheck[Geofence Check]
        GeoCheck -->|In/Out Status| Loitering[Loitering Detector]
        GeoCheck -->|Zone Entry| Tailgating[Tailgating Detector]

        %% Branch 2: Object Interaction
        ParallelProcess -->|Object Classes| ObjCheck[Prohibited Object Detector]
        ObjCheck -->|Intersection| ObjFusion[Person-Object Association]

        %% Branch 3: Pose & Gait
        ParallelProcess -->|Crop/Frame| PoseEst[Pose Estimation]
        PoseEst -->|Keypoints| SuddenMove[Sudden Movement Detector]

        PoseEst -->|Skeleton Sequence| OpenGaitModule[OpenGait Pipeline]

        subgraph OpenGait [OpenGait Submodule]
            OpenGaitModule --> PreTreat["Pretreatment (Alignment/Silhouette)"]
            PreTreat --> GaitNet[Gait Recognition Network]
            GaitNet --> GaitFeat[Gait Feature Extraction]
        end
    end

    %% --- FUSION & DECISION ---
    subgraph Decision [Fusion & Decision Making]
        Loitering -->|Time > Threshold| BehaviorFusion(Behavior Fusion)
        Tailgating -->|Dist < Threshold| BehaviorFusion
        ObjFusion -->|Match Found| BehaviorFusion
        SuddenMove -->|Velocity > Limit| BehaviorFusion
        GaitFeat -->|ID Match/Mismatch| BehaviorFusion

        BehaviorFusion --> LogicCheck{Anomaly Detected?}
    end

    %% --- OUTPUT ---
    subgraph Output [Alerting & Logging]
        LogicCheck -- Yes --> TriggerAlert[Trigger Alert]
        LogicCheck -- No --> RenderUI

        TriggerAlert --> LogEvent[Log to File/Database]
        TriggerAlert --> VisAlert["Visual Overlay (Bounding Box/Color)"]
        TriggerAlert --> SoundAlert[Audio Alarm]
        TriggerAlert --> NetAlert[Network/Email Alert]

        VisAlert --> RenderUI[Render Output Frame]
        RenderUI --> Display[Display Monitor]
    end

    %% Apply Classes
    class LoadConfig,LoadRules,LoadZones config;
    class ObjDetect,Tracker,PoseEst,OpenGaitModule,GaitNet process;
    class GeoCheck,LogicCheck,ParallelProcess decision;
    class LogEvent storage;
    class OpenGait external;
```
