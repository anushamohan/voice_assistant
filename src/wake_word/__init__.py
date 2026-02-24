"""
Wake word detection for Bumblebee Voice Assistant.
Uses OpenWakeWord with custom 'Hey Bumblebee' model.
"""

from .detector import BumblebeeWakeWordDetector

__all__ = ["BumblebeeWakeWordDetector"]
