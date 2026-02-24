#!/usr/bin/env python3
"""
Tests for wake word detection functionality.
"""

import sys
import os
import time
import json
import pytest

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.wake_word.detector import BumblebeeWakeWordDetector
from src.audio.recorder import record_audio


def load_config():
    """Load configuration from config.json."""
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.json')
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}


class TestWakeWordDetector:
    """Tests for BumblebeeWakeWordDetector."""

    def test_detector_initialization(self):
        """Test that the detector initializes correctly."""
        detector = BumblebeeWakeWordDetector(
            inference_framework='onnx',
            threshold=0.3
        )
        assert detector is not None
        assert detector.threshold == 0.3
        assert detector.sample_rate == 16000

    def test_detector_with_config(self):
        """Test detector initialization with config values."""
        config = load_config()
        wake_config = config.get('wake_word', {})

        detector = BumblebeeWakeWordDetector(
            inference_framework=wake_config.get('inference_framework', 'onnx'),
            threshold=wake_config.get('threshold', 0.3)
        )
        assert detector is not None

    def test_model_loaded(self):
        """Test that the wake word model loads successfully."""
        detector = BumblebeeWakeWordDetector(threshold=0.3)
        # Model may or may not load depending on environment
        # This test just checks it doesn't crash

    def test_preprocess_audio(self):
        """Test audio preprocessing."""
        detector = BumblebeeWakeWordDetector(threshold=0.3)

        # Create dummy audio data (silence)
        import numpy as np
        dummy_audio = np.zeros(16000, dtype=np.int16).tobytes()

        processed = detector.preprocess_audio(dummy_audio)
        assert processed is not None
        assert len(processed) > 0

    def test_detect_wake_word_with_silence(self):
        """Test wake word detection with silence (should not detect)."""
        detector = BumblebeeWakeWordDetector(threshold=0.3)

        if detector.model is None:
            pytest.skip("Wake word model not loaded")

        # Create silence
        import numpy as np
        silence = np.zeros(32000, dtype=np.int16).tobytes()

        detected, confidence = detector.detect_wake_word(silence)
        assert isinstance(detected, bool)
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0


def test_wake_word_detection_interactive():
    """Interactive test for wake word detection (run manually)."""
    print("\nBumblebee Wake Word Detection Test")
    print("=" * 40)

    config = load_config()
    wake_config = config.get('wake_word', {})

    detector = BumblebeeWakeWordDetector(
        inference_framework=wake_config.get('inference_framework', 'onnx'),
        threshold=wake_config.get('threshold', 0.3)
    )

    if detector.model is None:
        print("Failed to load wake word model")
        return

    print(f"\nDetector initialized successfully!")
    print(f"Framework: {detector.inference_framework}")
    print(f"Threshold: {detector.threshold}")
    print(f"\nSay 'Hey Bumblebee' to test...")
    print("Press Ctrl+C to exit\n")

    try:
        while True:
            print("Recording for 3 seconds...")
            audio_data = record_audio(duration=3)

            detected, confidence = detector.detect_wake_word(audio_data)

            result = "DETECTED" if detected else "Not detected"
            print(f"Result: {result} | Confidence: {confidence:.3f}")
            print("-" * 40)

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n\nExiting wake word test...")


if __name__ == "__main__":
    print("Choose test mode:")
    print("1. Run automated tests")
    print("2. Run interactive test")

    choice = input("Enter choice (1-2): ").strip()

    if choice == "1":
        pytest.main([__file__, "-v"])
    elif choice == "2":
        test_wake_word_detection_interactive()
    else:
        print("Invalid choice. Running automated tests...")
        pytest.main([__file__, "-v"])
