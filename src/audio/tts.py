"""
Text-to-Speech Module for Bumblebee Voice Assistant
Converts text to spoken audio using various TTS engines.
"""

import os
import time
import tempfile
from typing import Optional

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False


class TextToSpeech:
    """
    Text-to-Speech converter supporting multiple TTS engines.
    """

    def __init__(self, engine: str = "gtts", language: str = "en"):
        """
        Initialize the TTS engine.

        Args:
            engine: TTS engine ('gtts', 'pyttsx3', 'system')
            language: Language code for speech synthesis
        """
        self.engine = engine
        self.language = language
        self._pygame_initialized = False

        if engine == "gtts" and not HAS_GTTS:
            raise ImportError("gTTS not installed. Install with: pip install gTTS")

        if engine == "gtts" and not HAS_PYGAME:
            raise ImportError("pygame not installed. Install with: pip install pygame")

    def _init_pygame(self):
        """Initialize pygame mixer if needed."""
        if not self._pygame_initialized and HAS_PYGAME:
            try:
                pygame.mixer.init()
                self._pygame_initialized = True
            except Exception as e:
                print(f"Failed to initialize pygame mixer: {e}")

    def speak(self, text: str) -> bool:
        """
        Convert text to speech and play it.

        Args:
            text: Text to speak

        Returns:
            True if successful, False otherwise
        """
        if not text:
            return False

        try:
            if self.engine == "gtts":
                return self._speak_gtts(text)
            elif self.engine == "pyttsx3":
                return self._speak_pyttsx3(text)
            elif self.engine == "system":
                return self._speak_system(text)
            else:
                return self._speak_gtts(text)

        except Exception as e:
            print(f"TTS error: {e}")
            # Fallback: print the text
            print(f"[TTS Output]: {text}")
            return False

    def _speak_gtts(self, text: str) -> bool:
        """Speak using Google TTS."""
        self._init_pygame()

        # Generate speech
        tts = gTTS(text=text, lang=self.language)

        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        temp_path = temp_file.name
        temp_file.close()

        try:
            tts.save(temp_path)

            # Play audio
            pygame.mixer.music.load(temp_path)
            pygame.mixer.music.play()

            # Wait for playback to complete
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            return True

        finally:
            # Cleanup
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def _speak_pyttsx3(self, text: str) -> bool:
        """Speak using pyttsx3 (offline)."""
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return True
        except ImportError:
            print("pyttsx3 not installed. Install with: pip install pyttsx3")
            return False

    def _speak_system(self, text: str) -> bool:
        """Speak using system TTS (macOS say command)."""
        import subprocess
        import sys

        if sys.platform == "darwin":
            subprocess.run(["say", text])
            return True
        elif sys.platform == "linux":
            # Try espeak
            try:
                subprocess.run(["espeak", text])
                return True
            except FileNotFoundError:
                print("espeak not found. Install with: sudo apt-get install espeak")
                return False
        else:
            print("System TTS not supported on this platform")
            return False

    def save_to_file(self, text: str, filename: str) -> bool:
        """
        Save speech to audio file.

        Args:
            text: Text to convert
            filename: Output filename

        Returns:
            True if successful
        """
        try:
            if self.engine == "gtts":
                tts = gTTS(text=text, lang=self.language)
                tts.save(filename)
                return True
            else:
                print("File saving only supported with gTTS engine")
                return False

        except Exception as e:
            print(f"Failed to save speech: {e}")
            return False

    def cleanup(self):
        """Cleanup resources."""
        if self._pygame_initialized:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


def speak(text: str, language: str = "en") -> bool:
    """
    Convenience function to speak text.

    Args:
        text: Text to speak
        language: Language code

    Returns:
        True if successful
    """
    tts = TextToSpeech(language=language)
    return tts.speak(text)


# Legacy function for compatibility
def speak_response(text: str):
    """Legacy function for backward compatibility."""
    speak(text)


if __name__ == "__main__":
    print("Testing Text-to-Speech...")

    tts = TextToSpeech()
    tts.speak("Hello! I am Bumblebee, your voice assistant. How can I help you today?")

    print("TTS test complete.")
