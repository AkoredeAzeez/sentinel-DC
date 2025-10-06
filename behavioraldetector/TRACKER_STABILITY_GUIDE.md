# Tracker ID Stability - Troubleshooting Guide

## Problem: Tracker Losing Track IDs & Reassigning New IDs to Same Person

This is one of the most common issues in multi-object tracking. Here's how to fix it.

---

## Quick Diagnosis

### Symptom 1: IDs Change Frequently During Occlusions
**Problem:** Track buffer too low  
**Solution:** Increase `track_buffer` to 60-90 frames

### Symptom 2: Same Person Gets Multiple IDs Simultaneously  
**Problem:** `new_track_thresh` too low or `match_thresh` too low  
**Solution:** Increase `new_track_thresh` to 0.6-0.7 and `match_thresh` to 0.7-0.8

### Symptom 3: IDs Swap Between People
**Problem:** `match_thresh` too low (matching wrong boxes)  
**Solution:** Increase `match_thresh` to 0.75-0.85

### Symptom 4: Person Disappears Briefly, Gets New ID on Return
**Problem:** Track buffer too short OR appearance matching disabled  
**Solution:** 
- Increase `track_buffer` to 60-120 frames
- Enable ReID: `with_reid: True`
- Lower `appearance_thresh` to 0.2-0.3

---

## BotSort Parameter Tuning Guide

### Critical Parameters for ID Stability

#### 1. `track_buffer` (Frames to keep lost tracks alive)
```yaml
track_buffer: 60  # Recommended: 1-3 seconds worth of frames
```

**What it does:**  
When a person is occluded or detector misses them, the tracker keeps their ID "alive" for this many frames, hoping to re-match when they reappear.

**Tuning:**
- **Too low (10-20 frames):** IDs lost quickly, new IDs created after brief occlusions
- **Too high (200-300 frames):** "Ghost" tracks interfere with new detections, causing confusion
- **Sweet spot:** 60-90 frames @ 30fps (2-3 seconds)

**Adjust based on:**
- Occlusion frequency: More occlusions → higher buffer (90-120)
- Scene density: Crowded scenes → lower buffer (45-60) to reduce confusion
- FPS: Higher FPS → higher buffer (scale proportionally)

---

#### 2. `new_track_thresh` (Threshold to start new track)
```yaml
new_track_thresh: 0.6  # Recommended: 0.6-0.7
```

**What it does:**  
When a detection can't be matched to existing tracks, it needs this confidence score to become a NEW track. Higher = more strict about creating new IDs.

**Tuning:**
- **Too low (0.2-0.3):** New IDs created easily, same person gets multiple IDs
- **Too high (0.8-0.9):** Legitimate new people aren't tracked
- **Sweet spot:** 0.6-0.7

**If you see duplicate IDs on same person:**
→ INCREASE to 0.7-0.8

---

#### 3. `match_thresh` (Matching threshold for association)
```yaml
match_thresh: 0.7  # Recommended: 0.7-0.8
```

**What it does:**  
How similar a detection must be to an existing track to be matched (uses IoU - Intersection over Union). Higher = stricter matching.

**Tuning:**
- **Too low (0.3-0.5):** Wrong matches, IDs swap between people
- **Too high (0.9+):** Missed matches, same person gets new IDs
- **Sweet spot:** 0.7-0.8

**If IDs are swapping between people:**
→ INCREASE to 0.8-0.85

**If same person keeps getting new IDs:**
→ DECREASE to 0.65-0.7

---

#### 4. `track_high_thresh` & `track_low_thresh` (Detection confidence thresholds)
```yaml
track_high_thresh: 0.4   # First-stage matching
track_low_thresh: 0.2    # Second-stage recovery
```

**What they do:**  
Two-stage matching: First tries to match high-confidence detections, then recovers lost tracks with lower-confidence detections.

**Tuning:**
- **Lower values:** Keep tracking even with weak detections (helps with occlusions)
- **Higher values:** Only track confident detections (cleaner but may lose IDs)

**For stable IDs with occasional occlusions:**
```yaml
track_high_thresh: 0.4
track_low_thresh: 0.2
```

---

#### 5. ReID (Re-Identification) Settings
```yaml
with_reid: True           # Enable appearance-based re-identification
appearance_thresh: 0.25   # Appearance similarity threshold
proximity_thresh: 0.5     # Min IoU to consider for ReID
```

**What it does:**  
Uses visual appearance features (person's clothing, color, etc.) to re-identify people after long occlusions.

**Tuning:**

**Using YOLO built-in features (no external model):**
```yaml
with_reid: True
model: auto               # Uses YOLO's embeddings
appearance_thresh: 0.25   # Lower because YOLO features aren't perfect
```

**Using dedicated ReID model (OSNet, etc.):**
```yaml
with_reid: True
model: osnet_x0_25        # Or path to ReID model
appearance_thresh: 0.6    # Higher because dedicated model is better
```

**When to use:**
- ✅ People disappear behind obstacles frequently
- ✅ Camera view has regular occlusions
- ✅ Need to track people across long gaps
- ❌ Static camera with no occlusions (adds overhead)

---

## Recommended Configurations

### Configuration 1: Static Camera, Low Occlusion (Warehouse, Parking Lot)
```yaml
tracker_type: botsort
track_high_thresh: 0.5
track_low_thresh: 0.2
new_track_thresh: 0.7
track_buffer: 45          # Shorter buffer OK
match_thresh: 0.75        # Stricter matching
fuse_score: True
gmc_method: none          # No camera movement
with_reid: False          # Not needed
```

### Configuration 2: Moving Camera or Frequent Occlusions (Retail, Hallways)
```yaml
tracker_type: botsort
track_high_thresh: 0.4
track_low_thresh: 0.2
new_track_thresh: 0.6
track_buffer: 90          # Longer buffer for occlusions
match_thresh: 0.7
fuse_score: True
gmc_method: sparseOptFlow # Compensate camera movement
with_reid: True           # ReID helps after occlusions
appearance_thresh: 0.25
proximity_thresh: 0.5
model: auto
```

### Configuration 3: Crowded Scene, Many People (Mall, Stadium)
```yaml
tracker_type: botsort
track_high_thresh: 0.5
track_low_thresh: 0.25
new_track_thresh: 0.7     # Higher to avoid duplicate IDs
track_buffer: 60
match_thresh: 0.8         # Stricter to avoid swaps
fuse_score: True
gmc_method: sparseOptFlow
with_reid: True
appearance_thresh: 0.3    # Help distinguish similar-looking people
proximity_thresh: 0.6
model: auto
```

---

## Advanced Troubleshooting

### Issue: IDs Still Unstable After Tuning

**Check detection quality first:**
```python
# In your code, add this to see detection confidence:
if results.boxes is not None:
    for box in results.boxes:
        conf = float(box.conf[0])
        print(f"Detection confidence: {conf:.2f}")
```

**If average confidence < 0.5:**
- Lower YOLO `conf` threshold from 0.35 to 0.25
- Use a better YOLO model (yolo11m or yolo11l instead of yolo11n)
- Improve lighting/camera quality

---

### Issue: People Walking Close Together Swap IDs

**Solution 1: Increase match threshold**
```yaml
match_thresh: 0.85  # Very strict
```

**Solution 2: Enable ReID with lower appearance threshold**
```yaml
with_reid: True
appearance_thresh: 0.2  # Very lenient, helps distinguish
```

**Solution 3: Use dedicated ReID model**
Download OSNet and use it:
```yaml
with_reid: True
model: osnet_x0_25
appearance_thresh: 0.6
```

---

### Issue: IDs Lost During 180° Turns or Profile Changes

This is a **very hard** problem because the person's appearance changes drastically.

**Solutions:**
1. **Use dedicated ReID model** (much better at viewpoint invariance)
2. **Lower appearance_thresh** to 0.15-0.2
3. **Increase track_buffer** to 120-150 frames
4. Consider using **motion prediction** (BotSort uses Kalman filter internally)

---

### Issue: Too Many Track IDs Created (ID count keeps growing)

**Causes:**
- Dead tracks not being cleaned up
- `new_track_thresh` too low

**Solutions:**
```yaml
new_track_thresh: 0.7     # Increase
track_buffer: 45          # Decrease to clean up faster
```

---

## Monitoring & Debugging

### Add ID Stability Metrics to Your Code

```python
# Track ID statistics
active_ids = set()
total_ids_created = 0

while True:
    # ... your tracking code ...
    
    if results.boxes is not None:
        current_frame_ids = set()
        for box in results.boxes:
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id[0])
                current_frame_ids.add(track_id)
                
                if track_id not in active_ids:
                    total_ids_created += 1
                    print(f"NEW TRACK ID: {track_id}")
        
        active_ids = current_frame_ids
        
        # Print stats every 30 frames
        if frame_idx % 30 == 0:
            print(f"Frame {frame_idx}: {len(active_ids)} active IDs, "
                  f"{total_ids_created} total created")
```

**What to look for:**
- `total_ids_created` should grow slowly
- If it grows linearly with frames → IDs being recreated constantly
- If `active_ids` fluctuates wildly → tracking is unstable

---

## Performance Considerations

### ReID Impact on FPS
- **with_reid: False**: ~30-60 FPS
- **with_reid: True, model: auto**: ~25-50 FPS (10-20% slower)
- **with_reid: True, model: osnet_x0_25**: ~15-30 FPS (30-50% slower)

### GMC (Global Motion Compensation) Impact
- **gmc_method: none**: Fastest
- **gmc_method: sparseOptFlow**: ~5-10% slower (recommended)
- **gmc_method: orb**: ~3-5% slower (good balance)

---

## Summary: Quick Fixes

**Problem: IDs changing during brief occlusions**
→ Increase `track_buffer` to 60-90

**Problem: Same person has multiple IDs**
→ Increase `new_track_thresh` to 0.6-0.7

**Problem: IDs swapping between people**  
→ Increase `match_thresh` to 0.75-0.85

**Problem: IDs lost during long occlusions**
→ Enable ReID: `with_reid: True`, `appearance_thresh: 0.25`

**Problem: Moving camera causes ID switches**
→ Enable GMC: `gmc_method: sparseOptFlow`

---

## Testing Your Configuration

1. **Run on a short video clip (30-60 seconds)**
2. **Count how many unique track IDs are created**
3. **Compare to actual number of people in video**
4. **Adjust parameters iteratively**

**Target:** Total IDs created should be ≤ 1.5x actual people count

Example: 
- 5 people in video
- Good tracking: 5-7 total IDs created
- Poor tracking: 20+ total IDs created

---

**Current Optimized Config:** `tracker_configs/botsort_stable_ids.yaml`

Test it and adjust based on your specific use case!
