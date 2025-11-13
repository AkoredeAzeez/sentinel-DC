# Before and After Examples - Task 3: Logging

This document shows specific examples of how print statements were converted to logging in `main.py`.

## Example 1: NEW TRACK ID (Noise → DEBUG)

### Before:
```python
if track_id not in track_id_stats['all_ids_seen']:
    track_id_stats['all_ids_seen'].add(track_id)
    track_id_stats['total_ids_created'] += 1
    track_id_stats['id_created_frame'][track_id] = frame_idx
    print(f"[Frame {frame_idx}] NEW TRACK ID: {track_id} (Total: {track_id_stats['total_ids_created']})")
```

### After:
```python
if track_id not in track_id_stats['all_ids_seen']:
    track_id_stats['all_ids_seen'].add(track_id)
    track_id_stats['total_ids_created'] += 1
    track_id_stats['id_created_frame'][track_id] = frame_idx
    logger.debug(f"NEW TRACK ID: {track_id} (Total: {track_id_stats['total_ids_created']}) at frame {frame_idx}")
```

**Rationale:** Track ID creation is low-level debugging information that creates noise in the terminal. By using `logger.debug()`, this information is only displayed when debug logging is enabled.

---

## Example 2: Frame Processing Progress (Milestone → INFO)

### Before:
```python
if frame_idx % 100 == 0:
    avg_ids_per_person = track_id_stats['total_ids_created'] / max(1, len(track_id_stats['active_ids']))
    print(f"Processed {frame_idx} frames... "
          f"Active IDs: {len(track_id_stats['active_ids'])}, "
          f"Total created: {track_id_stats['total_ids_created']}, "
          f"Avg IDs/person: {avg_ids_per_person:.1f}")
```

### After:
```python
if frame_idx % 100 == 0:
    avg_ids_per_person = track_id_stats['total_ids_created'] / max(1, len(track_id_stats['active_ids']))
    logger.info(f"Processed {frame_idx} frames - "
          f"Active IDs: {len(track_id_stats['active_ids'])}, "
          f"Total created: {track_id_stats['total_ids_created']}, "
          f"Avg IDs/person: {avg_ids_per_person:.1f}")
```

**Rationale:** Progress milestones are important information that users should see during normal operation. Using `logger.info()` ensures these messages appear in standard logging output with proper timestamps.

---

## Example 3: End of Video (Info → INFO)

### Before:
```python
ret, frame = cap.read()
if not ret:
    print("End of video reached or read error")
    break
```

### After:
```python
ret, frame = cap.read()
if not ret:
    logger.info("End of video reached or read error")
    break
```

**Rationale:** This is informational status that should be logged with a timestamp for operational awareness.

---

## Example 4: Initialization Summary (Print → INFO)

### Before:
```python
print(f"\n{'='*50}")
print("INITIALIZATION SUMMARY")
print(f"{'='*50}")
print(f"Video source: {cfg['input']}")
print(f"Frame dimensions: {frame_width}x{frame_height}")
print(f"FPS: {fps:.2f}")
print(f"Security mode: {security_mode}")
print(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
```

### After:
```python
logger.info("=" * 50)
logger.info("INITIALIZATION SUMMARY")
logger.info("=" * 50)
logger.info(f"Video source: {cfg['input']}")
logger.info(f"Frame dimensions: {frame_width}x{frame_height}")
logger.info(f"FPS: {fps:.2f}")
logger.info(f"Security mode: {security_mode}")
logger.info(f"Door monitoring: {'Enabled' if has_doors else 'Disabled'}")
```

**Rationale:** Initialization details are important operational information that should be timestamped and logged properly for diagnostics and audit trails.

---

## Example 5: Error Handling (Print → ERROR)

### Before:
```python
try:
    results = model.track(frame, **track_kwargs)[0]
except Exception as e:
    print(f"YOLO tracking error on frame {frame_idx}: {e}")
    processing_errors += 1
    if processing_errors > max_errors:
        print("Too many processing errors, stopping")
        break
```

### After:
```python
try:
    results = model.track(frame, **track_kwargs)[0]
except Exception as e:
    logger.error(f"YOLO tracking error on frame {frame_idx}: {e}")
    processing_errors += 1
    if processing_errors > max_errors:
        logger.error("Too many processing errors, stopping")
        break
```

**Rationale:** Errors should be logged at ERROR level with timestamps for proper error tracking and debugging.

---

## Example 6: Warnings (Print → WARNING)

### Before:
```python
if stability_ratio > 2.0:
    print("\n⚠️  RECOMMENDATION: Tracker is creating too many IDs!")
    print("   → Try increasing 'new_track_thresh' to 0.7")
    print("   → Try increasing 'match_thresh' to 0.75-0.8")
    print("   → See TRACKER_STABILITY_GUIDE.md for details")
```

### After:
```python
if stability_ratio > 2.0:
    logger.warning("RECOMMENDATION: Tracker is creating too many IDs!")
    logger.warning("   → Try increasing 'new_track_thresh' to 0.7")
    logger.warning("   → Try increasing 'match_thresh' to 0.75-0.8")
    logger.warning("   → See TRACKER_STABILITY_GUIDE.md for details")
```

**Rationale:** Recommendations and warnings should be logged at WARNING level to draw attention while maintaining proper logging structure.

---

## Example 7: Debug Information (Print → DEBUG)

### Before:
```python
pose_events = [e for e in events if e.get('type') in [
    'criminal_behavior', 'suspicious_behavior', 'aggressive_behavior',
    'person_in_distress', 'group_coordination', 'blocking_behavior',
    'threatening_formation', 'stalking_behavior'
]]
if pose_events:
    print(f"[DEBUG] Pose events detected: {len(pose_events)}")
```

### After:
```python
pose_events = [e for e in events if e.get('type') in [
    'criminal_behavior', 'suspicious_behavior', 'aggressive_behavior',
    'person_in_distress', 'group_coordination', 'blocking_behavior',
    'threatening_formation', 'stalking_behavior'
]]
if pose_events:
    logger.debug(f"Pose events detected: {len(pose_events)}")
```

**Rationale:** Debugging information like event counts should use `logger.debug()` to avoid cluttering the terminal during normal operation.

---

## Benefits of These Changes

1. **Structured Output:** All log messages now have timestamps and module names
2. **Filterable:** Can adjust logging level to see more or less detail
3. **Parseable:** Log format is consistent and can be parsed by log analysis tools
4. **Professional:** Follows Python logging best practices
5. **Maintainable:** Easy to adjust logging levels without changing code

## Output Comparison

### Before (Print Statements):
```
[Frame 100] NEW TRACK ID: 5 (Total: 5)
[Frame 150] NEW TRACK ID: 6 (Total: 6)
Processed 200 frames... Active IDs: 3, Total created: 6, Avg IDs/person: 2.0
YOLO tracking error on frame 250: Invalid frame
End of video reached or read error

==================================================
INITIALIZATION SUMMARY
==================================================
Video source: sample.mp4
Frame dimensions: 1920x1080
```

### After (Logging):
```
2025-11-13 15:22:33 - __main__ - INFO - ==================================================
2025-11-13 15:22:33 - __main__ - INFO - INITIALIZATION SUMMARY
2025-11-13 15:22:33 - __main__ - INFO - ==================================================
2025-11-13 15:22:33 - __main__ - INFO - Video source: sample.mp4
2025-11-13 15:22:33 - __main__ - INFO - Frame dimensions: 1920x1080
2025-11-13 15:22:33 - __main__ - INFO - FPS: 30.00
2025-11-13 15:22:35 - __main__ - INFO - Processed 200 frames - Active IDs: 3, Total created: 6, Avg IDs/person: 2.0
2025-11-13 15:22:36 - __main__ - ERROR - YOLO tracking error on frame 250: Invalid frame
2025-11-13 15:22:38 - __main__ - INFO - End of video reached or read error
```

Note: Track ID creation messages (noise) would only appear with DEBUG logging level enabled.

## Interactive Prompts (Intentionally NOT Changed)

These remain as `print()` statements because they are for user interaction:

```python
# Still uses print() - correct!
response = input("\nAre there doors in this video frame that you want to monitor for tailgating? (y/n): ")

# Still uses print() - correct!
print("\nSelect security level:")
print("1. Standard (assume_first_authorized)")
print("2. Proximity-based (pure_proximity)")  
print("3. High security (aggressive detection)")
```

**Rationale:** Interactive prompts should remain as `print()` statements because they require immediate visibility to the user without timestamp formatting.
