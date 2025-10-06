# BotSort Tracker - Quick Reference Card

## Current Configuration: `botsort_stable_ids.yaml`

### Key Parameters (Optimized for ID Stability)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `track_buffer` | 60 | Frames to keep lost tracks alive (2 sec @ 30fps) |
| `new_track_thresh` | 0.6 | Threshold to create NEW track (HIGHER = fewer duplicate IDs) |
| `match_thresh` | 0.7 | Threshold to match detection to existing track (HIGHER = less ID swapping) |
| `track_high_thresh` | 0.4 | First-stage matching confidence |
| `track_low_thresh` | 0.2 | Second-stage recovery confidence |
| `with_reid` | True | Use appearance features for re-identification |
| `appearance_thresh` | 0.25 | Appearance similarity threshold (LOWER = more lenient) |
| `gmc_method` | sparseOptFlow | Camera motion compensation |

---

## Quick Troubleshooting

### Symptom → Solution

**Same person gets multiple IDs**
```yaml
new_track_thresh: 0.7    # Increase from 0.6
match_thresh: 0.75       # Increase from 0.7
```

**IDs swap between people**
```yaml
match_thresh: 0.8        # Increase from 0.7
appearance_thresh: 0.3   # Increase from 0.25
```

**IDs lost during brief occlusions**
```yaml
track_buffer: 90         # Increase from 60
with_reid: True          # Enable if False
```

**Too many total IDs created**
```yaml
new_track_thresh: 0.7    # Increase
track_buffer: 45         # Decrease to clean up faster
```

---

## Visual Feedback in Video

### Bounding Box Colors:
- 🟡 **Yellow** (0-10 frames): Newly created track
- 🟠 **Orange** (10-30 frames): Recent track  
- 🟢 **Green** (30+ frames): Stable track

### On-Screen Stats:
```
Frame: 1234 | Active: 5 | Total IDs: 7 | Switches: 2
```
- **Active**: Current number of tracked people
- **Total IDs**: Total unique IDs created (target: ≤1.5x actual people)
- **Switches**: Potential ID reassignments detected

---

## Expected Results

### Good Tracking:
- Total IDs ≈ 1.0-1.5x actual people count
- Most boxes show **green** color
- Switches < 10% of total IDs

### Poor Tracking:
- Total IDs > 3x actual people count
- Many **yellow** boxes (constantly creating new IDs)
- Switches > 30% of total IDs

---

## Real-Time Monitoring

Watch the console output for:
```
[Frame 123] NEW TRACK ID: 7 (Total: 7)
```

**Good**: New IDs appear infrequently  
**Bad**: New IDs appear every few frames

---

## End-of-Video Report

Check the **ID Stability Ratio**:
```
ID stability ratio: 1.2 (target: ≤1.5, yours: GOOD ✓)
```

- **≤1.5**: Excellent tracking
- **1.5-3.0**: Acceptable, minor tuning needed
- **>3.0**: Poor tracking, requires tuning

---

## Quick Test Procedure

1. Run on 30-60 second clip
2. Count actual people in video manually
3. Check "Total unique IDs created" in final report
4. Calculate: `Total IDs / Actual People`
5. Target: ≤ 1.5

**Example:**
- Video has 5 people
- Tracker created 7 IDs
- Ratio: 7/5 = 1.4 ✓ GOOD

---

## When to Use Each Config

### Static Camera, Few Occlusions
Use: `botsort_default.yaml`
- Simpler, faster
- No ReID needed

### Moving Camera or Frequent Occlusions  
Use: `botsort_stable_ids.yaml` ✓ (Current)
- ReID enabled
- GMC for camera motion
- Balanced parameters

### Crowded Scene, Many People
Create custom config:
```yaml
new_track_thresh: 0.7    # Higher
match_thresh: 0.8        # Stricter
appearance_thresh: 0.3   # Help distinguish
```

---

## Advanced: ReID Models

### Using YOLO Features (Current - Recommended)
```yaml
with_reid: True
model: auto
appearance_thresh: 0.25
```
✓ No extra model needed  
✓ Fast (~5-10% FPS impact)  
✗ Less accurate than dedicated model

### Using OSNet ReID Model
```yaml
with_reid: True
model: osnet_x0_25
appearance_thresh: 0.6
```
✓ Better accuracy  
✓ Better viewpoint invariance  
✗ Slower (~30% FPS impact)  
✗ Requires downloading model

---

## Files Reference

- **Config File**: `tracker_configs/botsort_stable_ids.yaml`
- **Full Guide**: `TRACKER_STABILITY_GUIDE.md`
- **Main Script**: `main.py` (has real-time monitoring built-in)

---

**Last Updated:** October 2024  
**Version:** 1.0 - Optimized for ID Stability
