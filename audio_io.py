"""Recording and loading audio. Everything is returned as mono float32."""

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44100


def list_input_devices():
    """Print every device that can record."""
    # sounddevice is imported here so the rest of the project (and the
    # tests) still work on a machine where PortAudio is not available.
    import sounddevice as sd

    devices = sd.query_devices()
    for index in range(len(devices)):
        device = devices[index]
        if device["max_input_channels"] > 0:
            print(index, device["name"])


def record(seconds, sample_rate=SAMPLE_RATE, device=None):
    """Record from the microphone. Returns (audio, sample_rate)."""
    import sounddevice as sd

    frames = int(seconds * sample_rate)
    data = sd.rec(frames, samplerate=sample_rate, channels=1,
                  dtype="float32", device=device)
    sd.wait()
    return data[:, 0].copy(), sample_rate


def load_file(path):
    """Load a wav/flac/ogg file and mix it down to mono."""
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    return mono, sample_rate


def save_file(path, audio, sample_rate):
    sf.write(path, audio, sample_rate)
