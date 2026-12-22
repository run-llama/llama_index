"""Shared test setup for the Gemini Live voice agent."""

from unittest.mock import MagicMock

import pyaudio

# audio_interface creates a PyAudio instance at import time, and PortAudio fails
# to initialize on hosts without an audio device (such as CI runners). The tests
# never open a real stream, so stub the class before the package is imported.
pyaudio.PyAudio = MagicMock(name="PyAudio")
