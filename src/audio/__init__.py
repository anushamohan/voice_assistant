"""
Audio processing components for Bumblebee Voice Assistant.
Includes recording, speech-to-text, and text-to-speech.
"""

from .recorder import record_audio
from .stt import SpeechToText
from .tts import TextToSpeech

__all__ = ["record_audio", "SpeechToText", "TextToSpeech"]
