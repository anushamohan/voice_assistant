#!/usr/bin/env python3
"""
Bumblebee Voice Assistant - Main Entry Point

Usage:
    python main.py              # Run the voice assistant
    python main.py --test       # Run component tests
    python main.py --config     # Show current configuration
"""

import asyncio
import argparse
import json
import os
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.assistant import StreamlinedBumblebee


def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from file."""
    try:
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load config: {e}")
    return {}


def show_config(config: dict):
    """Display current configuration."""
    print("\nCurrent Configuration:")
    print("=" * 50)
    print(json.dumps(config, indent=2))
    print("=" * 50)

    # Check environment variables
    print("\nEnvironment Variables:")
    env_vars = [
        'ANTHROPIC_API_KEY',
        'OPENAI_API_KEY',
        'OPENWEATHER_API_KEY',
        'HOME_ASSISTANT_URL',
        'HOME_ASSISTANT_TOKEN'
    ]
    for var in env_vars:
        value = os.getenv(var)
        status = "Set" if value else "Not set"
        print(f"  {var}: {status}")


def run_tests():
    """Run component tests."""
    print("\nRunning component tests...")
    print("=" * 50)

    # Test imports
    print("\n1. Testing imports...")
    try:
        from src.audio.recorder import record_audio
        print("   - Audio recorder: OK")
    except ImportError as e:
        print(f"   - Audio recorder: FAILED ({e})")

    try:
        from src.audio.stt import SpeechToText
        print("   - Speech-to-text: OK")
    except ImportError as e:
        print(f"   - Speech-to-text: FAILED ({e})")

    try:
        from src.audio.tts import TextToSpeech
        print("   - Text-to-speech: OK")
    except ImportError as e:
        print(f"   - Text-to-speech: FAILED ({e})")

    try:
        from src.wake_word.detector import BumblebeeWakeWordDetector
        print("   - Wake word detector: OK")
    except ImportError as e:
        print(f"   - Wake word detector: FAILED ({e})")

    try:
        from src.core.memory import ConversationMemory
        print("   - Conversation memory: OK")
    except ImportError as e:
        print(f"   - Conversation memory: FAILED ({e})")

    try:
        from src.core.function_calling import function_registry
        print("   - Function calling: OK")
    except ImportError as e:
        print(f"   - Function calling: FAILED ({e})")

    # Test wake word model
    print("\n2. Testing wake word model...")
    try:
        from src.wake_word.detector import BumblebeeWakeWordDetector
        detector = BumblebeeWakeWordDetector(threshold=0.3)
        if detector.model:
            print("   - Wake word model: LOADED")
        else:
            print("   - Wake word model: NOT LOADED")
    except Exception as e:
        print(f"   - Wake word model: FAILED ({e})")

    # Test memory
    print("\n3. Testing conversation memory...")
    try:
        from src.core.memory import ConversationMemory
        memory = ConversationMemory()
        memory.add_interaction("test", "test response", intent="test")
        print("   - Memory storage: OK")
    except Exception as e:
        print(f"   - Memory storage: FAILED ({e})")

    print("\n" + "=" * 50)
    print("Tests completed!")


async def main_async(config: dict):
    """Async main function."""
    print("Starting Bumblebee Voice Assistant...")

    assistant = StreamlinedBumblebee(config)

    if not await assistant.initialize():
        print("Failed to initialize assistant")
        return

    await assistant.run()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Bumblebee Voice Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py              Run the voice assistant
    python main.py --test       Run component tests
    python main.py --config     Show current configuration
        """
    )

    parser.add_argument(
        '--test',
        action='store_true',
        help='Run component tests'
    )
    parser.add_argument(
        '--config',
        action='store_true',
        help='Show current configuration'
    )
    parser.add_argument(
        '--config-file',
        type=str,
        default='config.json',
        help='Path to configuration file'
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config_file)

    if args.test:
        run_tests()
    elif args.config:
        show_config(config)
    else:
        try:
            asyncio.run(main_async(config))
        except KeyboardInterrupt:
            print("\nGoodbye!")
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
