"""Fake piano notes for testing the pitch detector.

These are not real piano recordings, but they copy the things that make
piano pitch detection hard:
  - partials are slightly stretched (string stiffness / inharmonicity)
  - higher partials die away faster than lower ones
  - low notes have a very weak or missing fundamental
  - a noisy hammer thump at the start
  - background noise, and an optional microphone high-pass filter
"""

import math
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import notes


def inharmonicity(midi):
    """Rough B coefficient: smallest in the middle, bigger at both ends."""
    return 4e-4 * (0.3 * math.exp((60 - midi) / 15.0)
                   + math.exp((midi - 60) / 20.0))


def synth_piano_note(midi, sample_rate=44100, duration=2.0, detune_cents=0.0,
                     noise_db=-40.0, lead_silence=0.2, mic_highpass_hz=None,
                     weak_bass=True, seed=0):
    rng = np.random.default_rng(seed)
    f0 = notes.midi_to_freq(midi + detune_cents / 100.0)
    b = inharmonicity(midi)

    count = int(duration * sample_rate)
    t = np.arange(count) / sample_rate
    note = np.zeros(count)

    base_tau = 4.0 * math.exp(-(midi - 21) / 35.0) + 0.4
    h = 1
    while h <= 60:
        freq = f0 * h * math.sqrt(1.0 + b * h * h)
        if freq > 0.45 * sample_rate:
            break
        amp = (1.0 / h) * rng.uniform(0.7, 1.3)
        if weak_bass and h == 1 and midi < 48:
            amp = amp * 10.0 ** (-(48 - midi) / 10.0)
        tau = base_tau / (1.0 + 0.4 * (h - 1))
        phase = rng.uniform(0, 2 * math.pi)
        note += amp * np.exp(-t / tau) * np.sin(2 * math.pi * freq * t + phase)
        h += 1

    # short linear attack
    attack = int(0.005 * sample_rate)
    note[:attack] *= np.linspace(0.0, 1.0, attack)

    # hammer thump: a burst of noise in the first 20 ms
    thump_len = int(0.02 * sample_rate)
    thump = rng.normal(0, 1, thump_len) * np.linspace(1.0, 0.0, thump_len)
    note[:thump_len] += 0.3 * np.max(np.abs(note)) * thump

    note = 0.5 * note / np.max(np.abs(note))

    if mic_highpass_hz is not None:
        sos = signal.butter(2, mic_highpass_hz, btype="highpass",
                            fs=sample_rate, output="sos")
        note = signal.sosfilt(sos, note)

    silence = np.zeros(int(lead_silence * sample_rate))
    audio = np.concatenate([silence, note])
    noise_level = 0.5 * 10.0 ** (noise_db / 20.0)
    audio = audio + rng.normal(0, noise_level, len(audio))
    return audio.astype(np.float32), sample_rate
