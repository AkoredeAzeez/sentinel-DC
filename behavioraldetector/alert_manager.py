"""
Centralized Alert Manager for Behavioral Detection System

This module provides a single source for generating alerts based on behavior
detection events with consistent messaging and risk scoring logic.
"""
import logging
from typing import Optional, Dict, Any


class AlertManager:
    """
    Centralized alert generation system for behavioral detection.
    
    This class provides consistent alert messaging and risk-based filtering
    for all behavior detection events in the system.
    """
    
    # Behavior key to alert message mapping
    BEHAVIOR_MESSAGES = {
        'conflict': "High probability of conflict",
        'stalking': "Potential stalking detected",
        'loitering': "Escalating loitering pattern",
        'cluster': "Suspicious cluster forming",
        'access_attempt': "Unauthorized access attempt likely"
    }
    
    # Risk score thresholds
    RISK_THRESHOLD_LOW = 4.0
    RISK_THRESHOLD_HIGH = 7.0
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the AlertManager.
        
        Args:
            logger: Optional logger instance. If not provided, creates a default logger.
        """
        self.logger = logger or logging.getLogger(__name__)
    
    def generate_alert(
        self, 
        track_id: int, 
        behavior_key: str, 
        risk_score: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate an alert based on behavior key and risk score.
        
        Args:
            track_id: The tracked object identifier
            behavior_key: The behavior category key
            risk_score: The computed risk score (0-10 scale)
            metadata: Optional metadata for additional context
            
        Returns:
            Alert message string if alert should be generated, None otherwise
        """
        # Score < 4.0: No alert (DEBUG log only)
        if risk_score < self.RISK_THRESHOLD_LOW:
            self.logger.debug(
                f"Low risk behavior detected: track_id={track_id}, "
                f"behavior={behavior_key}, score={risk_score:.2f}"
            )
            return None
        
        # Score 4.0 - 6.9: Medium Risk
        if risk_score < self.RISK_THRESHOLD_HIGH:
            message = f"Suspicious Behavior Detected: Track ID {track_id} (Score: {risk_score:.2f})"
            self.logger.warning(message)
            return message
        
        # Score >= 7.0: High Risk - Use specific message from mapping
        specific_message = self.BEHAVIOR_MESSAGES.get(behavior_key)
        if specific_message:
            message = f"{specific_message}: Track ID {track_id} (Score: {risk_score:.2f})"
        else:
            # Fallback for unmapped behavior keys
            message = f"High Risk Alert: Track ID {track_id}, Behavior: {behavior_key} (Score: {risk_score:.2f})"
        
        self.logger.warning(message)
        return message
    
    def generate_multi_track_alert(
        self,
        track_ids: list,
        behavior_key: str,
        risk_score: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Generate an alert for multiple tracks (e.g., group behavior).
        
        Args:
            track_ids: List of tracked object identifiers
            behavior_key: The behavior category key
            risk_score: The computed risk score (0-10 scale)
            metadata: Optional metadata for additional context
            
        Returns:
            Alert message string if alert should be generated, None otherwise
        """
        # Same risk thresholds apply
        if risk_score < self.RISK_THRESHOLD_LOW:
            self.logger.debug(
                f"Low risk group behavior: track_ids={track_ids}, "
                f"behavior={behavior_key}, score={risk_score:.2f}"
            )
            return None
        
        track_ids_str = ", ".join(str(tid) for tid in track_ids)
        
        if risk_score < self.RISK_THRESHOLD_HIGH:
            message = f"Suspicious Group Behavior: Track IDs [{track_ids_str}] (Score: {risk_score:.2f})"
            self.logger.warning(message)
            return message
        
        specific_message = self.BEHAVIOR_MESSAGES.get(behavior_key)
        if specific_message:
            message = f"{specific_message}: Track IDs [{track_ids_str}] (Score: {risk_score:.2f})"
        else:
            message = f"High Risk Group Alert: Track IDs [{track_ids_str}], Behavior: {behavior_key} (Score: {risk_score:.2f})"
        
        self.logger.warning(message)
        return message
