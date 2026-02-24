"""
Speech-to-Text Module for Bumblebee Voice Assistant
Converts audio to text using various recognition engines.
"""

import io
from typing import Optional
from speech_recognition import Recognizer, AudioFile, AudioData, UnknownValueError, RequestError


class SpeechToText:
    """
    Speech-to-Text converter supporting multiple recognition engines.
    """

    def __init__(self, engine: str = "google", language: str = "en-US"):
        """
        Initialize the Speech-to-Text converter.

        Args:
            engine: Recognition engine ('google', 'sphinx', 'wit', 'azure', 'whisper')
            language: Language code for recognition
        """
        self.recognizer = Recognizer()
        self.engine = engine
        self.language = language

    def transcribe_audio(self, audio_data: bytes) -> Optional[str]:
        """
        Transcribe audio bytes to text.

        Args:
            audio_data: WAV audio data as bytes

        Returns:
            Transcribed text or None if failed
        """
        try:
            audio_file = io.BytesIO(audio_data)
            with AudioFile(audio_file) as source:
                audio = self.recognizer.record(source)
                return self._recognize(audio)

        except UnknownValueError:
            print("Could not understand audio")
            return None
        except RequestError as e:
            print(f"Speech recognition service error: {e}")
            return None
        except Exception as e:
            print(f"Speech recognition error: {e}")
            return None

    def transcribe_file(self, filename: str) -> Optional[str]:
        """
        Transcribe audio from file.

        Args:
            filename: Path to audio file

        Returns:
            Transcribed text or None if failed
        """
        try:
            with AudioFile(filename) as source:
                audio = self.recognizer.record(source)
                return self._recognize(audio)

        except UnknownValueError:
            print("Could not understand audio")
            return None
        except RequestError as e:
            print(f"Speech recognition service error: {e}")
            return None
        except Exception as e:
            print(f"Error reading audio file: {e}")
            return None

    def _recognize(self, audio: AudioData) -> str:
        """
        Perform recognition using configured engine.

        Args:
            audio: AudioData object

        Returns:
            Transcribed text
        """
        if self.engine == "google":
            return self.recognizer.recognize_google(audio, language=self.language)

        elif self.engine == "sphinx":
            # Offline recognition using CMU Sphinx
            return self.recognizer.recognize_sphinx(audio, language=self.language)

        elif self.engine == "wit":
            # Requires WIT_AI_KEY environment variable
            import os
            wit_key = os.getenv("WIT_AI_KEY")
            if not wit_key:
                raise ValueError("WIT_AI_KEY environment variable not set")
            return self.recognizer.recognize_wit(audio, key=wit_key)

        elif self.engine == "azure":
            # Requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION
            import os
            azure_key = os.getenv("AZURE_SPEECH_KEY")
            azure_region = os.getenv("AZURE_SPEECH_REGION", "westus")
            if not azure_key:
                raise ValueError("AZURE_SPEECH_KEY environment variable not set")
            return self.recognizer.recognize_azure(
                audio,
                key=azure_key,
                location=azure_region,
                language=self.language
            )

        elif self.engine == "whisper":
            # Uses OpenAI Whisper locally
            return self.recognizer.recognize_whisper(audio, language=self.language[:2])

        else:
            # Default to Google
            return self.recognizer.recognize_google(audio, language=self.language)

    def adjust_for_ambient_noise(self, audio_source, duration: float = 1.0):
        """
        Adjust recognizer for ambient noise.

        Args:
            audio_source: Audio source (microphone or file)
            duration: Duration to listen for ambient noise
        """
        self.recognizer.adjust_for_ambient_noise(audio_source, duration=duration)


def transcribe_audio(audio_data: bytes, language: str = "en-US") -> Optional[str]:
    """
    Convenience function to transcribe audio bytes.

    Args:
        audio_data: WAV audio data as bytes
        language: Language code

    Returns:
        Transcribed text or None
    """
    stt = SpeechToText(engine="google", language=language)
    return stt.transcribe_audio(audio_data)


if __name__ == "__main__":
    print("Testing Speech-to-Text...")

    # Test with a recording
    from .recorder import record_audio

    print("Say something (recording for 3 seconds)...")
    audio = record_audio(duration=3)

    stt = SpeechToText()
    text = stt.transcribe_audio(audio)

    if text:
        print(f"You said: {text}")
    else:
        print("Could not transcribe audio")
