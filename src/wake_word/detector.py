"""
Wake Word Detection for Bumblebee Voice Assistant
Uses OpenWakeWord framework with trained 'Hey Bumblebee' model.
"""

import numpy as np
import pyaudio
import wave
import io
import os
import sys
import time
import threading
import queue
from typing import Tuple, Optional
from collections import defaultdict, deque
from functools import partial

import scipy.signal

# Import the OpenWakeWord model
from .model import Model


class BumblebeeWakeWordDetector:
    """
    Integration wrapper for the trained 'Hey Bumblebee' wake word model.
    """

    def __init__(self,
                 inference_framework: str = "onnx",
                 threshold: float = 0.3,
                 sample_rate: int = 16000,
                 chunk_size: int = 1280):
        """
        Initialize the wake word detector.

        Args:
            inference_framework: 'onnx' or 'tflite'
            threshold: Detection threshold (0.0 to 1.0)
            sample_rate: Audio sample rate (must be 16000 for OpenWakeWord)
            chunk_size: Audio chunk size (1280 samples = 80ms)
        """
        self.inference_framework = inference_framework
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size

        # Audio setup
        self.audio = pyaudio.PyAudio()
        self.audio_queue = queue.Queue()
        self.is_listening = False

        # State for tracking scores
        self.state = defaultdict(partial(deque, maxlen=60))

        # Load OpenWakeWord model
        self.model = self._load_model(inference_framework)

        print(f"Bumblebee wake word detector initialized")
        print(f"   Framework: {inference_framework}")
        print(f"   Threshold: {threshold}")
        print(f"   Sample rate: {sample_rate}Hz")
        print(f"   Chunk size: {chunk_size} samples")

    def _load_model(self, inference_framework: str):
        """Load the OpenWakeWord model with Hey Bumblebee support."""
        try:
            # Get the directory where this module is located
            module_dir = os.path.dirname(os.path.abspath(__file__))

            # Save current directory and change to model directory
            old_cwd = os.getcwd()
            os.chdir(module_dir)

            # Load model with the specified framework
            model = Model(inference_framework=inference_framework)

            # Return to original directory
            os.chdir(old_cwd)

            print("OpenWakeWord model loaded successfully")
            return model

        except Exception as e:
            print(f"Failed to load wake word model: {e}")
            print("Make sure openwakeword is installed: pip install openwakeword")
            return None

    def preprocess_audio(self, audio_data: bytes, input_sample_rate: int = None) -> np.ndarray:
        """
        Preprocess audio data for OpenWakeWord model.

        Args:
            audio_data: Raw audio bytes (16-bit PCM) or WAV format
            input_sample_rate: Sample rate of input audio

        Returns:
            Preprocessed audio as numpy array
        """
        # Handle WAV format - extract raw PCM data
        if audio_data[:4] == b'RIFF':
            wf = wave.open(io.BytesIO(audio_data), 'rb')
            if input_sample_rate is None:
                input_sample_rate = wf.getframerate()
            audio_data = wf.readframes(wf.getnframes())
            wf.close()

        # Convert bytes to numpy array
        audio_np = np.frombuffer(audio_data, dtype=np.int16)

        # Handle multi-channel audio
        if len(audio_np.shape) == 2:
            audio_np = audio_np[:, 0]

        # Resample to 16kHz if needed
        if input_sample_rate is not None and input_sample_rate != 16000 and len(audio_np) > 0:
            num_samples = int(len(audio_np) * 16000 / input_sample_rate)
            audio_np = scipy.signal.resample(audio_np, num_samples).astype(np.int16)

        return audio_np

    def detect_wake_word(self, audio_data: bytes, input_sample_rate: int = None) -> Tuple[bool, float]:
        """
        Detect 'Hey Bumblebee' in audio data.

        Args:
            audio_data: Raw audio bytes (16-bit PCM or WAV)
            input_sample_rate: Sample rate of input audio

        Returns:
            Tuple of (detected: bool, confidence: float)
        """
        if self.model is None:
            return False, 0.0

        try:
            # Preprocess audio
            processed_audio = self.preprocess_audio(audio_data, input_sample_rate)

            # Process audio in chunks
            max_confidence = 0.0
            detected = False

            for i in range(0, len(processed_audio), self.chunk_size):
                chunk = processed_audio[i:i + self.chunk_size]

                if len(chunk) == self.chunk_size:
                    # Run model prediction
                    prediction = self.model.predict(chunk)

                    # Look for bumblebee predictions
                    for key in prediction.keys():
                        if 'bumblebee' in key.lower():
                            confidence = prediction[key]
                            max_confidence = max(max_confidence, confidence)

                            if confidence >= self.threshold:
                                detected = True
                                print(f"Hey Bumblebee detected! Confidence: {confidence:.3f}")

            return detected, max_confidence

        except Exception as e:
            print(f"Error in wake word detection: {e}")
            import traceback
            traceback.print_exc()
            return False, 0.0

    def start_continuous_listening(self, callback_func=None):
        """
        Start continuous listening for wake word.

        Args:
            callback_func: Function to call when wake word is detected
        """
        self.is_listening = True

        def audio_callback():
            stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )

            print("Listening for 'Hey Bumblebee'...")

            audio_buffer = b""
            buffer_duration = 2.0
            buffer_size = int(self.sample_rate * buffer_duration * 2)

            try:
                while self.is_listening:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    audio_buffer += data

                    # Keep buffer at fixed size
                    if len(audio_buffer) > buffer_size:
                        audio_buffer = audio_buffer[-buffer_size:]

                    # Analyze when we have enough audio
                    if len(audio_buffer) >= buffer_size:
                        detected, confidence = self.detect_wake_word(audio_buffer)

                        if detected:
                            print(f"'Hey Bumblebee' detected! (confidence: {confidence:.3f})")

                            if callback_func:
                                callback_func(confidence)

                            time.sleep(1.0)
                            audio_buffer = b""

                    time.sleep(0.01)

            except Exception as e:
                print(f"Error in continuous listening: {e}")
            finally:
                stream.stop_stream()
                stream.close()

        self.listen_thread = threading.Thread(target=audio_callback, daemon=True)
        self.listen_thread.start()

    def stop_listening(self):
        """Stop continuous listening."""
        self.is_listening = False
        print("Stopped listening for wake word")

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'audio'):
            try:
                self.audio.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    print("Testing Bumblebee Wake Word Detector...")

    detector = BumblebeeWakeWordDetector(
        inference_framework="onnx",
        threshold=0.3
    )

    if detector.model:
        print("Model loaded successfully!")
        print("Say 'Hey Bumblebee' to test...")

        def on_wake_word(confidence):
            print(f"Wake word callback triggered! Confidence: {confidence}")

        detector.start_continuous_listening(callback_func=on_wake_word)

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            detector.stop_listening()
            print("Test complete.")
    else:
        print("Failed to load model.")
