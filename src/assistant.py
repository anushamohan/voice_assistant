"""
Bumblebee Voice Assistant - Main Assistant Class
Core implementation with memory, function calling, and smart integrations.
"""

import asyncio
import os
import sys
import time
import io
import logging
from datetime import datetime
from typing import Optional, Dict, Any

from dotenv import load_dotenv
load_dotenv()

import pyaudio
import pygame

from .audio.recorder import record_audio
from .audio.tts import TextToSpeech
from .audio.stt import SpeechToText
from .wake_word.detector import BumblebeeWakeWordDetector
from .core.memory import ConversationMemory
from .core.function_calling import function_registry, function_executor, register_function

# LLM imports
try:
    import openai
except ImportError:
    openai = None

try:
    import anthropic
except ImportError:
    anthropic = None


# Register core functions
@register_function(
    name="get_time",
    description="Get current time",
    category="utility"
)
def get_time() -> str:
    """Get current time."""
    return datetime.now().strftime("It's %I:%M %p on %A, %B %d")


class StreamlinedBumblebee:
    """Streamlined Bumblebee Voice Assistant with core advanced features."""

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the Bumblebee assistant.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.logger = self._setup_logging()

        # Core components
        self.wake_word_detector = None
        self.speech_recognizer = None
        self.conversation_memory = None
        self.tts = None

        # LLM clients
        self.openai_client = None
        self.anthropic_client = None

        # Audio
        self.audio_interface = pyaudio.PyAudio()
        pygame.mixer.init()

        # State
        self.is_running = False

        self.logger.info("Bumblebee initializing...")

    def _setup_logging(self) -> logging.Logger:
        """Setup logging."""
        log_level = self.config.get('log_level', logging.INFO)
        log_file = self.config.get('log_file', 'bumblebee.log')

        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        return logging.getLogger("Bumblebee")

    async def initialize(self) -> bool:
        """Initialize all components."""
        try:
            # 1. Conversation Memory
            self.conversation_memory = ConversationMemory(
                max_history=self.config.get('max_history', 20),
                context_window=self.config.get('context_window', 3)
            )
            self.logger.info("Memory initialized")

            # 2. Wake Word Detection
            wake_config = self.config.get('wake_word', {})
            self.wake_word_detector = BumblebeeWakeWordDetector(
                inference_framework=wake_config.get('inference_framework', 'onnx'),
                threshold=wake_config.get('threshold', 0.1)
            )
            if self.wake_word_detector.model:
                self.logger.info("Wake word initialized")
            else:
                self.logger.warning("Wake word model not loaded")

            # 3. Speech Recognition
            self.speech_recognizer = SpeechToText(
                engine=self.config.get('stt_engine', 'google'),
                language=self.config.get('language', 'en-US')
            )
            self.logger.info("Speech recognition initialized")

            # 4. Text-to-Speech
            self.tts = TextToSpeech(
                engine=self.config.get('tts_engine', 'gtts'),
                language=self.config.get('tts_language', 'en')
            )
            self.logger.info("Text-to-speech initialized")

            # 5. LLM Setup
            await self._init_llm()

            self.logger.info("Bumblebee ready!")
            return True

        except Exception as e:
            self.logger.error(f"Initialization failed: {e}")
            return False

    async def _init_llm(self):
        """Initialize LLM clients."""
        # Try Anthropic first
        anthropic_key = os.getenv('ANTHROPIC_API_KEY')
        if anthropic and anthropic_key:
            try:
                self.anthropic_client = anthropic.Anthropic(api_key=anthropic_key)
                self.logger.info("Anthropic initialized")
            except Exception as e:
                self.logger.warning(f"Anthropic setup failed: {e}")

        # Fallback to OpenAI
        openai_key = os.getenv('OPENAI_API_KEY')
        if openai and openai_key:
            try:
                openai.api_key = openai_key
                self.openai_client = openai
                self.logger.info("OpenAI initialized")
            except Exception as e:
                self.logger.warning(f"OpenAI setup failed: {e}")

    async def listen_for_wake_word(self) -> bool:
        """Listen for 'Hey Bumblebee'."""
        try:
            audio_data = record_audio(duration=3)
            detected, confidence = self.wake_word_detector.detect_wake_word(audio_data)

            if detected:
                self.logger.info(f"Hey Bumblebee detected! ({confidence:.3f})")
                return True
            return False

        except Exception as e:
            self.logger.error(f"Wake word error: {e}")
            return False

    async def record_command(self) -> Optional[str]:
        """Record and transcribe user command."""
        try:
            self.logger.info("Recording command...")
            audio_data = record_audio(duration=5)

            text = self.speech_recognizer.transcribe_audio(audio_data)

            if text:
                self.logger.info(f"Heard: '{text}'")
                return text.lower()
            return None

        except Exception as e:
            self.logger.error(f"Speech recognition error: {e}")
            return None

    async def process_command(self, text: str) -> str:
        """Process command with memory and functions."""
        try:
            # 1. Check for direct function calls
            function_response = await self._try_function_call(text)
            if function_response:
                return function_response

            # 2. Use LLM for natural conversation
            llm_response = await self._get_llm_response(text)

            # 3. Store in memory
            self.conversation_memory.add_interaction(
                user_input=text,
                assistant_response=llm_response,
                intent=self._simple_intent(text),
                confidence=0.9
            )

            return llm_response

        except Exception as e:
            self.logger.error(f"Command processing error: {e}")
            return "Sorry, I had trouble processing that. Could you try again?"

    async def _try_function_call(self, text: str) -> Optional[str]:
        """Check if we should call a function directly."""
        text_lower = text.lower()

        # Weather
        if "weather" in text_lower:
            location = "current location"
            if " in " in text_lower:
                parts = text_lower.split(" in ")
                if len(parts) > 1:
                    location = parts[1].split()[0]

            result = await function_executor.execute_function("get_weather", {"location": location})
            if result["success"]:
                return result["result"]

        # Time
        if any(phrase in text_lower for phrase in ["what time", "time is it"]):
            result = await function_executor.execute_function("get_time", {})
            if result["success"]:
                return result["result"]

        # Reminders
        if "remind me" in text_lower:
            task = text_lower.replace("remind me to", "").replace("remind me", "").strip()
            result = await function_executor.execute_function("create_reminder", {"title": task})
            if result["success"]:
                return result["result"]

        if "my reminders" in text_lower or "show reminders" in text_lower:
            result = await function_executor.execute_function("get_reminders", {})
            if result["success"]:
                return result["result"]

        # Lights
        if "lights" in text_lower:
            action = "on" if any(word in text_lower for word in ["turn on", "on"]) else "off"
            result = await function_executor.execute_function("control_lights", {"action": action})
            if result["success"]:
                return result["result"]

        return None

    async def _get_llm_response(self, text: str) -> str:
        """Get response from LLM with context."""
        context = self.conversation_memory.get_conversation_context(3)
        user_summary = self.conversation_memory.get_user_context_summary()

        system_prompt = f"""You are Bumblebee, a helpful voice assistant. Be friendly, concise, and helpful.

You can:
- Get weather information
- Set and check reminders
- Tell time
- Control smart lights
- Have conversations and remember context

Current context: {user_summary if user_summary else 'New conversation'}

Keep responses conversational and under 100 words."""

        # Try Anthropic first
        if self.anthropic_client:
            try:
                messages = context + [{"role": "user", "content": text}]
                response = self.anthropic_client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=150,
                    system=system_prompt,
                    messages=messages
                )
                return response.content[0].text
            except Exception as e:
                self.logger.warning(f"Anthropic failed: {e}")

        # Fallback to OpenAI
        if self.openai_client:
            try:
                messages = [{"role": "system", "content": system_prompt}]
                messages.extend(context)
                messages.append({"role": "user", "content": text})

                response = openai.chat.completions.create(
                    model="gpt-3.5-turbo",
                    max_tokens=150,
                    messages=messages
                )
                return response.choices[0].message.content
            except Exception as e:
                self.logger.warning(f"OpenAI failed: {e}")

        # Simple fallback
        return self._simple_response(text)

    def _simple_intent(self, text: str) -> str:
        """Simple intent classification."""
        text_lower = text.lower()
        if "weather" in text_lower:
            return "weather"
        elif any(word in text_lower for word in ["remind", "reminder"]):
            return "reminder"
        elif "time" in text_lower:
            return "time"
        elif "light" in text_lower:
            return "smart_home"
        elif any(word in text_lower for word in ["hello", "hi", "hey"]):
            return "greeting"
        else:
            return "conversation"

    def _simple_response(self, text: str) -> str:
        """Fallback responses when LLMs aren't available."""
        intent = self._simple_intent(text)

        responses = {
            "greeting": "Hello! I'm Bumblebee. I can help with weather, reminders, time, and controlling lights.",
            "weather": "I can check the weather! Just say 'what's the weather' or 'weather in New York'.",
            "reminder": "I can help with reminders! Say 'remind me to [task]' or 'show my reminders'.",
            "time": f"It's {datetime.now().strftime('%I:%M %p')}",
            "smart_home": "I can control lights! Say 'turn on lights' or 'turn off lights'.",
            "conversation": "I'm here to help! I can check weather, set reminders, tell time, and control lights."
        }

        return responses.get(intent, responses["conversation"])

    async def speak(self, text: str):
        """Text to speech."""
        try:
            self.logger.info(f"Speaking: {text[:50]}...")
            self.tts.speak(text)

        except Exception as e:
            self.logger.error(f"TTS error: {e}")
            print(f"[Assistant]: {text}")

    async def run_interaction(self) -> bool:
        """Single interaction cycle."""
        try:
            # 1. Wait for wake word
            if not await self.listen_for_wake_word():
                return False

            # 2. Record command
            command = await self.record_command()
            if not command:
                await self.speak("I didn't catch that. Try again!")
                return False

            # 3. Process and respond
            response = await self.process_command(command)
            await self.speak(response)

            return True

        except Exception as e:
            self.logger.error(f"Interaction error: {e}")
            return False

    async def run(self):
        """Main run loop."""
        self.is_running = True

        print("\n" + "="*50)
        print("BUMBLEBEE VOICE ASSISTANT")
        print("="*50)
        print("- Conversation Memory")
        print("- Function Calling (Weather, Reminders, Time, Lights)")
        print("- Smart LLM Integration")
        print("- Wake Word Detection")
        print("")
        print("Say 'Hey Bumblebee' to start!")
        print("Press Ctrl+C to exit")
        print("="*50)

        try:
            while self.is_running:
                await self.run_interaction()
                await asyncio.sleep(0.1)

        except KeyboardInterrupt:
            self.logger.info("Shutting down...")
            await self.speak("Goodbye!")
        finally:
            self.cleanup()

    def cleanup(self):
        """Cleanup resources."""
        self.is_running = False
        if self.conversation_memory:
            self.conversation_memory.save_memory()
            self.conversation_memory.save_user_profile()

        if self.tts:
            self.tts.cleanup()

        self.audio_interface.terminate()
        pygame.mixer.quit()
        self.logger.info("Cleanup complete")


async def create_assistant(config: Dict[str, Any] = None) -> StreamlinedBumblebee:
    """Factory function to create and initialize the assistant."""
    assistant = StreamlinedBumblebee(config)
    await assistant.initialize()
    return assistant
