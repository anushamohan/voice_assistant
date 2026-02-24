"""
Audio Recording Module for Bumblebee Voice Assistant
Provides audio capture functionality using PyAudio.
"""

import pyaudio
import wave
import io
from typing import Optional


def record_audio(
    filename: str = "output.wav",
    duration: float = None,
    sample_rate: int = 16000,
    channels: int = 1,
    chunk_size: int = 1024
) -> bytes:
    """
    Record audio from microphone.

    Args:
        filename: Output filename (not used, kept for compatibility)
        duration: Recording duration in seconds
        sample_rate: Audio sample rate (default 16000 for OpenWakeWord)
        channels: Number of audio channels
        chunk_size: Audio buffer chunk size

    Returns:
        bytes: WAV audio data as bytes
    """
    FORMAT = pyaudio.paInt16

    p = pyaudio.PyAudio()

    stream = p.open(
        format=FORMAT,
        channels=channels,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk_size
    )

    print("Recording...")
    frames = []

    if duration:
        num_chunks = int(sample_rate / chunk_size * duration)
        for _ in range(num_chunks):
            data = stream.read(chunk_size)
            frames.append(data)
    else:
        # Record until stopped (for compatibility with original)
        try:
            while True:
                data = stream.read(chunk_size)
                frames.append(data)
        except KeyboardInterrupt:
            pass

    print("=== Recording finished ===")

    stream.stop_stream()
    stream.close()
    p.terminate()

    # Create in-memory WAV file
    audio_data = io.BytesIO()
    wf = wave.open(audio_data, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(sample_rate)
    wf.writeframes(b''.join(frames))
    wf.close()

    return audio_data.getvalue()


def record_audio_to_file(
    filename: str = "output.wav",
    duration: float = 5.0,
    sample_rate: int = 16000
) -> str:
    """
    Record audio and save to file.

    Args:
        filename: Output filename
        duration: Recording duration in seconds
        sample_rate: Audio sample rate

    Returns:
        str: Path to saved file
    """
    audio_data = record_audio(duration=duration, sample_rate=sample_rate)

    with open(filename, 'wb') as f:
        f.write(audio_data)

    return filename


class AudioRecorder:
    """
    Class-based audio recorder with more control options.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.format = pyaudio.paInt16

        self._audio: Optional[pyaudio.PyAudio] = None
        self._stream: Optional[pyaudio.Stream] = None
        self._frames = []
        self._is_recording = False

    def start_recording(self):
        """Start recording audio."""
        self._audio = pyaudio.PyAudio()
        self._stream = self._audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        self._frames = []
        self._is_recording = True
        print("Recording started...")

    def read_chunk(self) -> bytes:
        """Read a single chunk of audio."""
        if self._stream and self._is_recording:
            data = self._stream.read(self.chunk_size, exception_on_overflow=False)
            self._frames.append(data)
            return data
        return b''

    def stop_recording(self) -> bytes:
        """Stop recording and return audio data."""
        self._is_recording = False

        if self._stream:
            self._stream.stop_stream()
            self._stream.close()

        if self._audio:
            sample_width = self._audio.get_sample_size(self.format)
            self._audio.terminate()

            # Create WAV data
            audio_data = io.BytesIO()
            wf = wave.open(audio_data, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self._frames))
            wf.close()

            print("Recording stopped.")
            return audio_data.getvalue()

        return b''

    def record_for_duration(self, duration: float) -> bytes:
        """Record for a specific duration."""
        self.start_recording()

        num_chunks = int(self.sample_rate / self.chunk_size * duration)
        for _ in range(num_chunks):
            self.read_chunk()

        return self.stop_recording()

    @property
    def is_recording(self) -> bool:
        return self._is_recording


def main():
    """Interactive audio recording."""
    while True:
        choice = input("Choose an option:\n1. Record for specific duration\n2. Exit\nYour choice: ")

        if choice == '1':
            try:
                duration = float(input("Enter recording duration in seconds: "))
                audio_data = record_audio(duration=duration)
                print(f"Recorded {len(audio_data)} bytes of audio")
            except ValueError:
                print("Please enter a valid number")

        elif choice == '2':
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
