"""A steady fan must not be read as a note, and a note over a fan must be.

Run with:   python tests/test_fan.py
        or: pytest tests/test_fan.py
"""

import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import main
import notes
from synth import synth_piano_note


def make_fan(level, seed, seconds=3.0, sample_rate=44100):
    """Band-limited noise plus steady low tones, like a laptop fan."""
    rng = np.random.default_rng(seed)
    count = int(seconds * sample_rate)
    t = np.arange(count) / sample_rate
    sos = signal.butter(2, [20, 3000], btype="bandpass", fs=sample_rate,
                        output="sos")
    fan = signal.sosfilt(sos, rng.normal(0, 1, count))
    fan = fan / np.std(fan)
    base = rng.uniform(14, 18)
    for k in range(2, 8):
        fan = fan + (3.0 / k) * np.sin(2 * np.pi * base * k * t
                                       + rng.uniform(0, 6.28))
    return level * fan / np.std(fan)


def test_fan_alone_is_not_a_note():
    for level in (0.0005, 0.002, 0.01, 0.02):
        for seed in range(5):
            audio = make_fan(level, seed).astype(np.float32)
            assert main.transcribe(audio, 44100) is None, (level, seed)


def test_note_over_fan_is_found():
    wrong = []
    for midi in range(48, 100, 4):
        note, sr = synth_piano_note(midi, noise_db=-60.0, seed=midi,
                                    lead_silence=0.4)
        fan = make_fan(0.003, midi, seconds=len(note) / sr)
        audio = (note + fan[:len(note)]).astype(np.float32)
        result = main.transcribe(audio, sr)
        if result is None or result.midi != midi:
            wrong.append(notes.midi_to_name(midi))
    assert len(wrong) == 0, wrong


if __name__ == "__main__":
    test_fan_alone_is_not_a_note()
    test_note_over_fan_is_found()
    print("fan tests passed")
