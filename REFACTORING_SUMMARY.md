# Refactoring Summary: Alert System, Gait Parsing, and Logging

## Overview
This document summarizes the refactoring work completed to improve the behavioral detection system's alert management, gait-to-behavior parsing, and logging capabilities.

## Changes Made

### 1. Centralized Alert System (`alert_manager.py`)

**New File:** `behavioraldetector/alert_manager.py`

Created a new `AlertManager` class that serves as the single source for generating alerts with consistent messaging and risk-based filtering.

**Key Features:**
- **Risk-based filtering:**
  - Score < 4.0: No alert (DEBUG log only)
  - Score 4.0-6.9: Medium risk ("Suspicious Behavior Detected")
  - Score >= 7.0: High risk (specific behavior messages)

- **Behavior message mapping:**
  ```python
  'conflict' → "High probability of conflict"
  'stalking' → "Potential stalking detected"
  'loitering' → "Escalating loitering pattern"
  'cluster' → "Suspicious cluster forming"
  'access_attempt' → "Unauthorized access attempt likely"
  ```

- **Support for both single-track and multi-track alerts**

**Usage Example:**
```python
from alert_manager import AlertManager

alert_mgr = AlertManager()
message = alert_mgr.generate_alert(
    track_id=101,
    behavior_key='stalking',
    risk_score=7.5
)
# Output: "Potential stalking detected: Track ID 101 (Score: 7.50)"
```

### 2. Simplified Gait-to-Behavior Parsing

**Modified File:** `behavioraldetector/behavior_fusion.py`

Added `GAIT_TO_BEHAVIOR_MAP` dictionary and `process_gait_event()` method to simplify the mapping from detected gait patterns to behavioral alerts.

**GAIT_TO_BEHAVIOR_MAP:**
Maps 12 gait patterns across three categories:

**Suspicious Gaits:**
- stop_start → loitering (1.5)
- erratic_path → evasive_movement (2.0)
- zigzag_path → evasive_movement (2.5)
- wide_legged_stiff → concealment (3.0)
- hesitant_steps → loitering (2.0)

**Criminal/Evasive Gaits:**
- stalking_gait → stalking (7.0)
- loop_gait → loitering (4.0)
- tight_group_gait → cluster (5.0)
- sneak_gait → access_attempt (6.0)

**Emergency Gaits:**
- stumbling_unstable → medical_distress (5.0)
- running_glancing_back → panic_escape (4.0)
- sudden_sprint → theft_flight (6.0)

**Usage Example:**
```python
from behavior_fusion import FusionEngine

fusion = FusionEngine()
alert = fusion.process_gait_event('stalking_gait', track_id=202)
# Automatically generates alert via AlertManager if score >= 4.0
```

### 3. Reduced Terminal Noise with Logging

**New File:** `behavioraldetector/logger_setup.py`

Created centralized logging configuration to replace print statements throughout the codebase.

**Key Features:**
- Standard Python logging with consistent formatting
- Configurable log levels (INFO, DEBUG, WARNING, ERROR)
- Timestamped log messages
- Module-specific loggers

**Modified Files:**
- `behavioraldetector/main.py` (~50 print statements replaced)
- `behavioraldetector/utils.py` (error messages converted to logging)

**Logging Levels Used:**
- `logger.debug()` - Noise (track IDs, pose events)
- `logger.info()` - Milestones (initialization, progress, summaries)
- `logger.warning()` - Alerts and recommendations
- `logger.error()` - Errors and failures

**Usage Example:**
```python
from logger_setup import setup_logging
import logging

# In main()
setup_logging(logging.INFO)

logger = logging.getLogger(__name__)
logger.info("System initialized")
logger.debug("New track ID: 101")
logger.warning("High risk behavior detected")
logger.error("Failed to load configuration")
```

## Integration Points

### FusionEngine Integration
The `FusionEngine` class now:
1. Initializes an `AlertManager` instance in `__init__()`
2. Provides `process_gait_event()` method that:
   - Looks up gait type in `GAIT_TO_BEHAVIOR_MAP`
   - Extracts behavior_key and score
   - Calls `AlertManager.generate_alert()` for risk-based filtering
   - Returns the alert message or None

### Main Application Flow
```
main.py
  ├─ setup_logging() [from logger_setup]
  ├─ logger.info() for initialization steps
  ├─ FusionEngine() initialization
  │    └─ AlertManager() initialization
  └─ Gait detection → process_gait_event() → AlertManager → logging
```

## Testing

A comprehensive test suite was created (`/tmp/test_refactoring.py`) demonstrating:

1. **AlertManager functionality:**
   - Low risk scores (< 4.0) - no alerts
   - Medium risk scores (4.0-6.9) - generic alerts
   - High risk scores (>= 7.0) - specific behavior alerts
   - Multi-track alerts for group behaviors

2. **GAIT_TO_BEHAVIOR_MAP:**
   - All 12 gait patterns correctly mapped
   - Scores align with expected risk levels

3. **FusionEngine.process_gait_event():**
   - Correctly processes known gaits
   - Handles unknown gaits gracefully (debug log)
   - Integrates with AlertManager

**Test Results:** All tests passed successfully.

## Security

**CodeQL Security Scan:** 0 vulnerabilities found

## Benefits

1. **Consistency:** Single source of truth for alert generation
2. **Maintainability:** Easy to update alert messages and risk thresholds
3. **Clarity:** Business logic centralized in dictionaries and mappings
4. **Debugging:** Proper logging levels reduce noise while maintaining visibility
5. **Flexibility:** Easy to add new behavior patterns or adjust risk scores

## Migration Notes

**For Developers:**
- Use `AlertManager.generate_alert()` instead of custom print/log statements
- Reference `GAIT_TO_BEHAVIOR_MAP` for gait-to-behavior conversions
- Use `logger.debug/info/warning/error()` instead of `print()`
- Interactive user prompts should still use `print()` and `input()`

**Backward Compatibility:**
- Existing alert generation in other files still works
- Can be gradually migrated to use AlertManager
- No breaking changes to external APIs

## Future Enhancements

1. Add support for additional behavior keys in `AlertManager.BEHAVIOR_MESSAGES`
2. Extend `GAIT_TO_BEHAVIOR_MAP` with new gait patterns from pose analysis
3. Add configurable risk thresholds via config files
4. Implement alert history and deduplication
5. Add structured logging (JSON format) for external integrations
