#!/usr/bin/env python3
"""
Integration tests for the complete voice assistant pipeline.
"""

import sys
import os
import pytest
import asyncio

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestFullPipeline:
    """Integration tests for the full voice assistant pipeline."""

    @pytest.mark.asyncio
    async def test_assistant_initialization(self):
        """Test that the assistant initializes correctly."""
        from src.assistant import StreamlinedBumblebee

        assistant = StreamlinedBumblebee()
        success = await assistant.initialize()

        # Should initialize (may have warnings for missing API keys)
        assert assistant.conversation_memory is not None
        assert assistant.speech_recognizer is not None

    @pytest.mark.asyncio
    async def test_command_processing(self):
        """Test command processing without LLM."""
        from src.assistant import StreamlinedBumblebee

        assistant = StreamlinedBumblebee()
        await assistant.initialize()

        # Test time command
        response = await assistant.process_command("what time is it")
        assert response is not None
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_simple_intent_classification(self):
        """Test intent classification."""
        from src.assistant import StreamlinedBumblebee

        assistant = StreamlinedBumblebee()

        assert assistant._simple_intent("hello") == "greeting"
        assert assistant._simple_intent("what's the weather") == "weather"
        assert assistant._simple_intent("what time is it") == "time"
        assert assistant._simple_intent("turn on the lights") == "smart_home"
        assert assistant._simple_intent("remind me to call") == "reminder"

    @pytest.mark.asyncio
    async def test_memory_integration(self):
        """Test that memory works with the assistant."""
        from src.assistant import StreamlinedBumblebee

        assistant = StreamlinedBumblebee()
        await assistant.initialize()

        # Process a command
        await assistant.process_command("hello")

        # Check memory
        assert len(assistant.conversation_memory.history) >= 1


class TestWakeWordIntegration:
    """Integration tests for wake word detection."""

    def test_wake_word_with_pipeline(self):
        """Test wake word detector integrates with pipeline."""
        from src.wake_word.detector import BumblebeeWakeWordDetector

        detector = BumblebeeWakeWordDetector(threshold=0.3)
        assert detector is not None

        # Test preprocessing with dummy data
        import numpy as np
        dummy = np.zeros(16000, dtype=np.int16).tobytes()
        processed = detector.preprocess_audio(dummy)
        assert processed is not None


class TestServiceIntegration:
    """Integration tests for services."""

    def test_reminders_database(self):
        """Test reminder database operations."""
        from src.services.reminders import ReminderDatabase
        import tempfile

        # Use temp file for test
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name

        try:
            db = ReminderDatabase(db_path=db_path)

            # Add reminder
            reminder_id = db.add_reminder(
                title="Test Reminder",
                description="This is a test"
            )
            assert reminder_id > 0

            # Get reminders
            reminders = db.get_reminders()
            assert len(reminders) >= 1

            # Complete reminder
            success = db.complete_reminder(reminder_id)
            assert success == True

        finally:
            os.unlink(db_path)

    @pytest.mark.asyncio
    async def test_function_execution(self):
        """Test function execution through the registry."""
        from src.core.function_calling import function_executor

        # Test get_time function
        result = await function_executor.execute_function("get_time", {})
        assert result["success"] == True
        assert result["result"] is not None


class TestAudioIntegration:
    """Integration tests for audio components."""

    def test_audio_components_import(self):
        """Test that all audio components import correctly."""
        from src.audio.recorder import record_audio, AudioRecorder
        from src.audio.stt import SpeechToText
        from src.audio.tts import TextToSpeech

        assert record_audio is not None
        assert AudioRecorder is not None
        assert SpeechToText is not None
        assert TextToSpeech is not None

    def test_stt_with_recorder(self):
        """Test STT works with recorder output format."""
        from src.audio.stt import SpeechToText
        import numpy as np

        stt = SpeechToText()

        # Create dummy WAV data
        import io
        import wave

        audio_data = io.BytesIO()
        wf = wave.open(audio_data, 'wb')
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
        wf.close()

        # This should not raise an error (will just fail to transcribe silence)
        result = stt.transcribe_audio(audio_data.getvalue())
        # Result may be None for silence, which is expected


def run_all_integration_tests():
    """Run all integration tests."""
    print("\nRunning Integration Tests")
    print("=" * 60)

    pytest.main([
        __file__,
        "-v",
        "--tb=short"
    ])


if __name__ == "__main__":
    run_all_integration_tests()
