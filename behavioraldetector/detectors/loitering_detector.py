"""
Loitering Detection Module - Refactored for optimal integration
Handles detection of people staying in one area for extended periods
"""

import numpy as np
import time
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional
from .base_detector import BaseDetector, DetectionEvent


class LoiteringDetector(BaseDetector):
    """Detects when people stay in one area for too long (loitering behavior)"""
    
    def __init__(self, config: Dict, fps: float):
        """
        Initialize LoiteringDetector
        
        Args:
            config: Full configuration dictionary
            fps: Frames per second for time calculations
        """
        super().__init__(config, fps)
        
        # Extract loitering-specific config
        self.cfg = config.get('loiter', {})
        
        # Loitering parameters
        self.time_seconds = self.cfg.get('time_seconds', 10)
        self.spatial_spread_px = self.cfg.get('spatial_spread_px', 50)
        self.movement_threshold_px = self.cfg.get('movement_threshold_px', 30)
        self.alert_interval_sec = self.cfg.get('alert_interval_sec', 30)
        
        # New parameters for better integration
        self.min_confidence = self.cfg.get('min_confidence', 0.5)
        self.position_smoothing = self.cfg.get('position_smoothing', 0.1)
        self.zone_merge_distance = self.cfg.get('zone_merge_distance', 80)
        
        # Tracking state
        self.loiter_flags = set()
        self.loiter_start_times = {}
        self.last_alert_times = {}
        self.person_zones = {}  # Track which zone each person is loitering in
        self.zone_counter = 0
        
        # Advanced analysis - store position history internally
        self.position_history = defaultdict(lambda: deque(maxlen=max(300, int(self.fps * self.time_seconds * 2))))
        self.stationary_periods = defaultdict(list)
        
        # Smoothed positions for noise reduction
        self.smoothed_positions = {}
        
        # Performance tracking
        self.detection_stats = {
            'total_detections': 0,
            'false_positive_reductions': 0,
            'zone_formations': 0
        }
    
    def _smooth_position(self, track_id: int, new_position: Tuple[float, float]) -> Tuple[float, float]:
        """
        Apply position smoothing to reduce noise in tracking
        
        Args:
            track_id: Track ID
            new_position: New position (x, y)
            
        Returns:
            Smoothed position (x, y)
        """
        if track_id not in self.smoothed_positions:
            self.smoothed_positions[track_id] = new_position
            return new_position
        
        old_x, old_y = self.smoothed_positions[track_id]
        new_x, new_y = new_position
        
        # Exponential moving average
        alpha = self.position_smoothing
        smoothed_x = alpha * new_x + (1 - alpha) * old_x
        smoothed_y = alpha * new_y + (1 - alpha) * old_y
        
        self.smoothed_positions[track_id] = (smoothed_x, smoothed_y)
        return (smoothed_x, smoothed_y)
    
    def _extract_position_from_object(self, obj: Dict) -> Optional[Tuple[float, float]]:
        """
        Extract position from tracked object with better error handling
        
        Args:
            obj: Tracked object dictionary
            
        Returns:
            Position tuple (x, y) or None if extraction fails
        """
        try:
            # Handle different position formats with priority
            if 'tlbr' in obj and len(obj['tlbr']) >= 4:
                # tlbr format: [top, left, bottom, right]
                t, l, b, r = obj['tlbr'][:4]
                center_x = (l + r) / 2
                center_y = (t + b) / 2
                return (float(center_x), float(center_y))
            
            elif 'bbox' in obj and len(obj['bbox']) >= 4:
                # bbox format: [x, y, w, h]
                x, y, w, h = obj['bbox'][:4]
                center_x = x + w / 2
                center_y = y + h / 2
                return (float(center_x), float(center_y))
            
            elif 'center' in obj and len(obj['center']) >= 2:
                x, y = obj['center'][:2]
                return (float(x), float(y))
            
            elif 'position' in obj and len(obj['position']) >= 2:
                x, y = obj['position'][:2]
                return (float(x), float(y))
            
            elif 'x' in obj and 'y' in obj:
                return (float(obj['x']), float(obj['y']))
            
            else:
                # Fallback: try to find numerical values that could be coordinates
                numeric_keys = [k for k, v in obj.items() if isinstance(v, (int, float, list, tuple))]
                if len(numeric_keys) >= 2:
                    # This is a last resort - log a warning in production
                    pass
                
        except (ValueError, TypeError, IndexError, KeyError) as e:
            # Log error in production system
            pass
        
        return None
    
    def _update_position_history(self, tracked_objects: List[Dict]):
        """Update internal position history from tracked objects with better validation"""
        current_time = time.time()
        current_track_ids = set()
        
        for obj in tracked_objects:
            track_id = obj.get('track_id')
            if track_id is None:
                continue
            
            # Validate track_id type
            try:
                track_id = int(track_id)
                current_track_ids.add(track_id)
            except (ValueError, TypeError):
                continue
            
            # Extract and validate position
            raw_position = self._extract_position_from_object(obj)
            if raw_position is None:
                continue
            
            # Apply position smoothing
            smoothed_position = self._smooth_position(track_id, raw_position)
            x, y = smoothed_position
            
            # Validate coordinates are reasonable
            if not (0 <= x <= 10000 and 0 <= y <= 10000):  # Reasonable bounds check
                continue
            
            # Add to history
            self.position_history[track_id].append((x, y, current_time))
        
        # Clean up inactive tracks
        inactive_ids = set(self.position_history.keys()) - current_track_ids
        for tid in inactive_ids:
            # Clean up all related data
            self.position_history.pop(tid, None)
            self.smoothed_positions.pop(tid, None)
    
    def calculate_movement_metrics(self, history: deque) -> Dict:
        """
        Calculate movement metrics for a person's position history
        Enhanced with better error handling and additional metrics
        """
        if len(history) < 2:
            return {
                'total_distance': 0.0,
                'average_speed': 0.0,
                'max_displacement': 0.0,
                'stationary_ratio': 1.0,
                'spatial_spread': 0.0,
                'duration': 0.0,
                'position_variance': 0.0,
                'movement_consistency': 1.0
            }
        
        try:
            coords = np.array([[p[0], p[1]] for p in history])
            timestamps = np.array([p[2] for p in history])
            
            # Calculate total path distance
            distances = np.linalg.norm(np.diff(coords, axis=0), axis=1)
            total_distance = float(np.sum(distances))
            
            # Calculate time span
            total_time = float(timestamps[-1] - timestamps[0])
            if total_time <= 0:
                total_time = 1e-6
            
            # Average speed
            average_speed = total_distance / total_time
            
            # Maximum displacement from starting position
            start_pos = coords[0]
            displacements = np.linalg.norm(coords - start_pos, axis=1)
            max_displacement = float(np.max(displacements))
            
            # Calculate spatial spread (bounding box diagonal)
            min_coords = np.min(coords, axis=0)
            max_coords = np.max(coords, axis=0)
            spatial_spread = float(np.linalg.norm(max_coords - min_coords))
            
            # Position variance (measure of scatter)
            position_variance = float(np.mean(np.var(coords, axis=0)))
            
            # Stationary ratio with improved calculation
            movement_threshold = 5.0  # pixels per second
            stationary_count = 0
            
            for i in range(1, len(history)):
                prev_x, prev_y, prev_t = history[i-1]
                curr_x, curr_y, curr_t = history[i]
                
                dt = curr_t - prev_t
                if dt > 0:
                    speed = np.hypot(curr_x - prev_x, curr_y - prev_y) / dt
                    if speed < movement_threshold:
                        stationary_count += 1
            
            stationary_ratio = stationary_count / max(1, len(history) - 1)
            
            # Movement consistency (lower values indicate erratic movement)
            if len(distances) > 1:
                movement_consistency = 1.0 / (1.0 + float(np.std(distances) / (np.mean(distances) + 1e-6)))
            else:
                movement_consistency = 1.0
            
            return {
                'total_distance': total_distance,
                'average_speed': average_speed,
                'max_displacement': max_displacement,
                'spatial_spread': spatial_spread,
                'stationary_ratio': stationary_ratio,
                'duration': total_time,
                'position_variance': position_variance,
                'movement_consistency': movement_consistency
            }
            
        except Exception as e:
            # Return safe defaults on any calculation error
            return {
                'total_distance': 0.0,
                'average_speed': 0.0,
                'max_displacement': 0.0,
                'stationary_ratio': 1.0,
                'spatial_spread': 0.0,
                'duration': 0.0,
                'position_variance': 0.0,
                'movement_consistency': 1.0
            }
    
    def detect_loitering_zones(self) -> Dict[int, List[int]]:
        """
        Detect zones where multiple people might be loitering
        Enhanced with better clustering algorithm
        """
        zones = {}
        current_positions = {}
        
        # Get current positions for all people
        for tid, hist in self.position_history.items():
            if hist and len(hist) > 0:
                x, y, _ = hist[-1]
                current_positions[tid] = (x, y)
        
        if len(current_positions) < 2:
            return zones
        
        # Use improved clustering with merge distance
        zone_radius = max(self.spatial_spread_px * 1.5, self.zone_merge_distance)
        processed = set()
        zone_id = 0
        
        for tid, pos in current_positions.items():
            if tid in processed:
                continue
            
            # Find all people within zone radius
            zone_members = [tid]
            for other_tid, other_pos in current_positions.items():
                if other_tid != tid and other_tid not in processed:
                    distance = self.calculate_distance(pos, other_pos)
                    if distance <= zone_radius:
                        zone_members.append(other_tid)
            
            # Only create zones with multiple people
            if len(zone_members) > 1:
                zones[zone_id] = zone_members
                processed.update(zone_members)
                zone_id += 1
                self.detection_stats['zone_formations'] += 1
        
        return zones
    
    def analyze_loitering_behavior(self, tid: int, history: deque, timestamp: float) -> Tuple[bool, float, str]:
        """
        Analyze if a person is exhibiting loitering behavior
        Enhanced with better confidence calculation and filtering
        """
        if len(history) < 2:
            return False, 0.0, "Insufficient history"
        
        # Calculate duration
        duration = history[-1][2] - history[0][2]
        if duration < self.time_seconds:
            return False, 0.0, f"Duration too short: {duration:.1f}s < {self.time_seconds}s"
        
        # Calculate movement metrics
        metrics = self.calculate_movement_metrics(history)
        
        # Enhanced spatial spread check with variance consideration
        if metrics['spatial_spread'] >= self.spatial_spread_px:
            # Allow some tolerance based on movement consistency
            tolerance_factor = 1.0 + (0.3 * metrics['movement_consistency'])
            adjusted_threshold = self.spatial_spread_px * tolerance_factor
            
            if metrics['spatial_spread'] >= adjusted_threshold:
                return False, 0.0, f"Too much movement: {metrics['spatial_spread']:.1f}px >= {adjusted_threshold:.1f}px"
        
        # Enhanced confidence calculation
        base_confidence = 0.4
        
        # Duration factor (longer = more confident, with diminishing returns)
        max_duration_bonus = 0.25
        duration_factor = max_duration_bonus * (1 - np.exp(-duration / (self.time_seconds * 2)))
        
        # Stationary factor (less movement = more confident)
        stationary_factor = metrics['stationary_ratio'] * 0.2
        
        # Spatial containment factor (smaller spread = more confident)
        containment_factor = max(0.0, 0.15 * (1.0 - metrics['spatial_spread'] / self.spatial_spread_px))
        
        # Movement consistency factor (consistent patterns = more confident)
        consistency_factor = metrics['movement_consistency'] * 0.1
        
        # Position variance factor (low variance = more stationary = more confident)
        variance_factor = max(0.0, 0.1 * (1.0 - min(1.0, metrics['position_variance'] / 100)))
        
        confidence = (base_confidence + duration_factor + stationary_factor + 
                     containment_factor + consistency_factor + variance_factor)
        confidence = min(0.95, max(self.min_confidence, confidence))
        
        # Generate enhanced description
        description = (f"Loitering for {duration:.1f}s in {metrics['spatial_spread']:.1f}px area "
                      f"(stationary: {metrics['stationary_ratio']:.1%}, "
                      f"consistency: {metrics['movement_consistency']:.2f})")
        
        return True, confidence, description
    
    def should_alert(self, tid: int, timestamp: float) -> bool:
        """
        Check if we should generate an alert for this person
        Enhanced with better timing logic
        """
        # Check if already flagged
        if tid in self.loiter_flags:
            # Check alert interval
            if tid in self.last_alert_times:
                time_since_last_alert = timestamp - self.last_alert_times[tid]
                if time_since_last_alert < self.alert_interval_sec:
                    return False  # Too soon for another alert
            
            # Update last alert time and allow alert
            self.last_alert_times[tid] = timestamp
            return True
        else:
            # First time detection
            self.loiter_flags.add(tid)
            self.loiter_start_times[tid] = timestamp
            self.last_alert_times[tid] = timestamp
            self.detection_stats['total_detections'] += 1
            return True
    
    def cleanup_old_flags(self, active_track_ids: set, timestamp: float):
        """
        Clean up flags for people who are no longer being tracked
        Enhanced with better memory management
        """
        # Remove flags for inactive tracks
        inactive_ids = self.loiter_flags - active_track_ids
        for tid in inactive_ids:
            self.loiter_flags.discard(tid)
            self.loiter_start_times.pop(tid, None)
            self.last_alert_times.pop(tid, None)
            self.person_zones.pop(tid, None)
            self.smoothed_positions.pop(tid, None)
        
        # Clean up old position history more aggressively
        old_threshold = timestamp - (self.time_seconds * 3)  # Keep 3x the detection window
        for tid in list(self.position_history.keys()):
            if tid not in active_track_ids:
                del self.position_history[tid]
            else:
                # Remove old entries from history
                history = self.position_history[tid]
                while history and history[0][2] < old_threshold:
                    history.popleft()
                
                # If history becomes too small, remove the track
                if len(history) < 2:
                    self.loiter_flags.discard(tid)
                    self.loiter_start_times.pop(tid, None)
                    self.last_alert_times.pop(tid, None)
                    self.person_zones.pop(tid, None)
    
    def analyze(self, tracked_objects: List[Dict]) -> List[DetectionEvent]:
        """
        Main detection method for loitering behaviors
        Enhanced with better error handling and performance
        """
        try:
            self.update_frame_count()
            
            # Validate input
            if not isinstance(tracked_objects, list):
                return []
            
            # Update internal position history
            self._update_position_history(tracked_objects)
            
            detections = []
            timestamp = time.time()
            active_track_ids = set()
            
            # Extract active track IDs safely
            for obj in tracked_objects:
                if isinstance(obj, dict) and 'track_id' in obj:
                    try:
                        tid = int(obj['track_id'])
                        active_track_ids.add(tid)
                    except (ValueError, TypeError):
                        continue
            
            # Detect loitering zones
            loitering_zones = self.detect_loitering_zones()
            
            # Check each person for loitering behavior
            for tid, history in self.position_history.items():
                if len(history) < 2:
                    continue
                
                try:
                    # Analyze loitering behavior
                    is_loitering, confidence, description = self.analyze_loitering_behavior(
                        tid, history, timestamp
                    )
                    
                    if is_loitering and confidence >= self.min_confidence and self.should_alert(tid, timestamp):
                        # Check if person is in a loitering zone
                        zone_info = ""
                        for zone_id, zone_members in loitering_zones.items():
                            if tid in zone_members:
                                self.person_zones[tid] = zone_id
                                if len(zone_members) > 1:
                                    other_members = [m for m in zone_members if m != tid]
                                    zone_info = f" (zone {zone_id} with IDs: {other_members})"
                                break
                        
                        # Calculate enhanced metrics
                        metrics = self.calculate_movement_metrics(history)
                        
                        # Create detection event
                        detection = DetectionEvent(
                            event_type="loitering",
                            confidence=confidence,
                            track_ids=[tid],
                            description=description + zone_info,
                            detected=True,
                            timestamp=timestamp,
                            metadata={
                                'duration': metrics['duration'],
                                'spatial_spread': metrics['spatial_spread'],
                                'stationary_ratio': metrics['stationary_ratio'],
                                'average_speed': metrics['average_speed'],
                                'zone_id': self.person_zones.get(tid),
                                'zone_members': loitering_zones.get(self.person_zones.get(tid, -1), []),
                                'total_distance': metrics['total_distance'],
                                'max_displacement': metrics['max_displacement'],
                                'position_variance': metrics['position_variance'],
                                'movement_consistency': metrics['movement_consistency'],
                                'detector_name': 'LoiteringDetector',
                                'frame_count': self.frame_count
                            }
                        )
                        
                        detections.append(detection)
                        
                except Exception as e:
                    # Log error and continue with other tracks
                    continue
            
            # Clean up old flags and data
            self.cleanup_old_flags(active_track_ids, timestamp)
            
            return detections
            
        except Exception as e:
            # Return empty list on any major error
            return []
    
    def get_status(self) -> Dict:
        """Get current loitering detector status with enhanced information"""
        timestamp = time.time()
        
        loitering_people = []
        for tid in self.loiter_flags:
            start_time = self.loiter_start_times.get(tid, timestamp)
            duration = timestamp - start_time
            last_alert = self.last_alert_times.get(tid, 0)
            time_since_alert = timestamp - last_alert
            
            # Get current metrics if history available
            current_metrics = {}
            if tid in self.position_history and len(self.position_history[tid]) > 1:
                current_metrics = self.calculate_movement_metrics(self.position_history[tid])
            
            loitering_people.append({
                'track_id': tid,
                'duration': duration,
                'time_since_last_alert': time_since_alert,
                'zone_id': self.person_zones.get(tid),
                'spatial_spread': current_metrics.get('spatial_spread', 0),
                'stationary_ratio': current_metrics.get('stationary_ratio', 0),
                'position_count': len(self.position_history.get(tid, []))
            })
        
        return {
            'detector_name': 'LoiteringDetector',
            'active_loiterers': len(self.loiter_flags),
            'loitering_details': loitering_people,
            'tracked_histories': len(self.position_history),
            'total_position_records': sum(len(hist) for hist in self.position_history.values()),
            'detection_stats': self.detection_stats.copy(),
            'parameters': {
                'time_seconds': self.time_seconds,
                'spatial_spread_px': self.spatial_spread_px,
                'alert_interval_sec': self.alert_interval_sec,
                'min_confidence': self.min_confidence,
                'position_smoothing': self.position_smoothing
            },
            'frame_count': self.frame_count,
            'memory_usage': {
                'position_histories': len(self.position_history),
                'smoothed_positions': len(self.smoothed_positions),
                'active_flags': len(self.loiter_flags)
            }
        }
    
    def reset(self):
        """Reset all loitering state with enhanced cleanup"""
        super().reset()
        self.loiter_flags.clear()
        self.loiter_start_times.clear()
        self.last_alert_times.clear()
        self.person_zones.clear()
        self.position_history.clear()
        self.stationary_periods.clear()
        self.smoothed_positions.clear()
        self.zone_counter = 0
        
        # Reset stats
        self.detection_stats = {
            'total_detections': 0,
            'false_positive_reductions': 0,
            'zone_formations': 0
        }
    
    def get_debug_info(self, track_id: int) -> Dict:
        """
        Get detailed debug information for a specific track ID
        Useful for troubleshooting and parameter tuning
        """
        if track_id not in self.position_history:
            return {'error': f'Track ID {track_id} not found'}
        
        history = self.position_history[track_id]
        if len(history) < 2:
            return {'error': f'Insufficient history for track ID {track_id}'}
        
        metrics = self.calculate_movement_metrics(history)
        
        return {
            'track_id': track_id,
            'history_length': len(history),
            'is_flagged': track_id in self.loiter_flags,
            'zone_id': self.person_zones.get(track_id),
            'smoothed_position': self.smoothed_positions.get(track_id),
            'metrics': metrics,
            'start_time': self.loiter_start_times.get(track_id),
            'last_alert': self.last_alert_times.get(track_id),
            'position_history_sample': list(history)[-5:] if len(history) > 5 else list(history)
        }