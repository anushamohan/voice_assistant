#!/usr/bin/env python3
"""
Tests for the voice assistant pipeline.
"""

import sys
import os
import pytest
import asyncio
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestAudioRecorder:
    """Tests for audio recording functionality."""

    def test_import_recorder(self):
        """Test that recorder can be imported."""
        from src.audio.recorder import record_audio
        assert record_audio is not None

    def test_audio_recorder_class(self):
        """Test AudioRecorder class."""
        from src.audio.recorder import AudioRecorder
        recorder = AudioRecorder(sample_rate=16000)
        assert recorder.sample_rate == 16000
        assert recorder.channels == 1


class TestSpeechToText:
    """Tests for speech-to-text functionality."""

    def test_import_stt(self):
        """Test that STT can be imported."""
        from src.audio.stt import SpeechToText
        assert SpeechToText is not None

    def test_stt_initialization(self):
        """Test STT initialization."""
        from src.audio.stt import SpeechToText
        stt = SpeechToText(engine='google', language='en-US')
        assert stt.engine == 'google'
        assert stt.language == 'en-US'


class TestTextToSpeech:
    """Tests for text-to-speech functionality."""

    def test_import_tts(self):
        """Test that TTS can be imported."""
        from src.audio.tts import TextToSpeech
        assert TextToSpeech is not None

    def test_tts_initialization(self):
        """Test TTS initialization."""
        from src.audio.tts import TextToSpeech
        tts = TextToSpeech(engine='gtts', language='en')
        assert tts.engine == 'gtts'
        assert tts.language == 'en'


class TestConversationMemory:
    """Tests for conversation memory."""

    def test_import_memory(self):
        """Test that memory can be imported."""
        from src.core.memory import ConversationMemory
        assert ConversationMemory is not None

    def test_memory_initialization(self):
        """Test memory initialization."""
        from src.core.memory import ConversationMemory
        memory = ConversationMemory(max_history=10, context_window=3)
        assert memory.max_history == 10
        assert memory.context_window == 3

    def test_add_interaction(self):
        """Test adding an interaction."""
        from src.core.memory import ConversationMemory
        memory = ConversationMemory()
        memory.add_interaction(
            user_input="Hello",
            assistant_response="Hi there!",
            intent="greeting"
        )
        assert len(memory.history) == 1

    def test_get_conversation_context(self):
        """Test getting conversation context."""
        from src.core.memory import ConversationMemory
        memory = ConversationMemory()
        memory.add_interaction("Hello", "Hi!", intent="greeting")
        memory.add_interaction("How are you?", "I'm good!", intent="conversation")

        context = memory.get_conversation_context(2)
        assert len(context) == 4  # 2 turns * 2 messages each


class TestFunctionCalling:
    """Tests for function calling framework."""

    def test_import_function_calling(self):
        """Test that function calling can be imported."""
        from src.core.function_calling import function_registry, function_executor
        assert function_registry is not None
        assert function_executor is not None

    def test_register_function(self):
        """Test registering a function."""
        from src.core.function_calling import function_registry, register_function

        @register_function(
            name="test_function",
            description="A test function",
            category="test"
        )
        def test_func(x: int) -> int:
            return x * 2

        func = function_registry.get_function("test_function")
        assert func is not None
        assert func.name == "test_function"

    @pytest.mark.asyncio
    async def test_execute_function(self):
        """Test executing a registered function."""
        from src.core.function_calling import function_registry, function_executor, register_function

        @register_function(
            name="multiply_test",
            description="Multiply by 2",
            category="test"
        )
        def multiply(x: int) -> int:
            return x * 2

        result = await function_executor.execute_function("multiply_test", {"x": 5})
        assert result["success"] == True
        assert result["result"] == 10


class TestServices:
    """Tests for service integrations."""

    def test_import_weather(self):
        """Test weather service import."""
        from src.services.weather import WeatherService
        assert WeatherService is not None

    def test_import_reminders(self):
        """Test reminders service import."""
        from src.services.reminders import ReminderDatabase
        assert ReminderDatabase is not None

    def test_import_smart_home(self):
        """Test smart home service import."""
        from src.services.smart_home import HomeAssistantClient
        assert HomeAssistantClient is not None

    def test_import_web(self):
        """Test web service import."""
        from src.services.web import WebSearchService, WikipediaService
        assert WebSearchService is not None
        assert WikipediaService is not None


class TestAssistant:
    """Tests for the main assistant."""

    def test_import_assistant(self):
        """Test assistant import."""
        from src.assistant import StreamlinedBumblebee
        assert StreamlinedBumblebee is not None

    def test_assistant_initialization(self):
        """Test assistant initialization."""
        from src.assistant import StreamlinedBumblebee
        assistant = StreamlinedBumblebee()
        assert assistant is not None
        assert assistant.is_running == False


def run_interactive_pipeline_test():
    """Run interactive pipeline test."""
    print("\nBumblebee Voice Assistant - Pipeline Test")
    print("=" * 60)

    print("\nTesting individual components:")

    # Test 1: Audio recording
    print("\n1. Testing audio recording...")
    try:
        from src.audio.recorder import record_audio
        print("   Recording 2 seconds of audio...")
        audio_data = record_audio(duration=2)
        print(f"   Recorded {len(audio_data)} bytes of audio")
    except Exception as e:
        print(f"   Audio recording failed: {e}")

    # Test 2: Speech recognition
    print("\n2. Testing speech recognition...")
    try:
        from src.audio.stt import SpeechToText
        from src.audio.recorder import record_audio

        stt = SpeechToText()
        print("   Say something for speech recognition test...")
        test_audio = record_audio(duration=3)
        text = stt.transcribe_audio(test_audio)
        if text:
            print(f"   Recognized: '{text}'")
        else:
            print("   Could not recognize speech")
    except Exception as e:
        print(f"   Speech recognition failed: {e}")

    # Test 3: Intent classification
    print("\n3. Testing intent classification...")
    from src.assistant import StreamlinedBumblebee
    assistant = StreamlinedBumblebee()

    test_phrases = [
        "what time is it",
        "hello there",
        "how's the weather",
        "remind me to call mom"
    ]

    for phrase in test_phrases:
        intent = assistant._simple_intent(phrase)
        response = assistant._simple_response(phrase)
        print(f"   '{phrase}' -> {intent}")

    print("\n" + "=" * 60)
    print("Pipeline test completed!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        run_interactive_pipeline_test()
    else:
        pytest.main([__file__, "-v"])
