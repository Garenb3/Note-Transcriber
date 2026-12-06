"""Harder, more realistic tests than test_pitch.py.

Real recordings have problems the clean synthetic notes do not:
quiet playing, a loud key thump, mains hum, room noise, a dull tone with
few partials, notes released early, sympathetic strings ringing.

Run with:   python tests/test_stress.py
"""

import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import notes
import main
from synth import synth_piano_note


def lowpass(audio, sr, cutoff):
    if cutoff > 0.45 * sr:
        return audio
    sos = signal.butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
    return signal.sosfilt(sos, audio)


def make_case(midi, kind, seed):
    """Build one test recording. Returns (audio, sample_rate)."""
    rng = np.random.default_rng(seed + 1000)
    options = {"noise_db": -40.0, "seed": seed}

    if kind == "starts at once":
        options["lead_silence"] = 0.0
    elif kind == "starts late":
        options["lead_silence"] = 1.0
    elif kind == "short note":
        options["duration"] = 0.5
    elif kind == "laptop mic":
        options["mic_highpass_hz"] = 100.0

    audio, sr = synth_piano_note(midi, **options)
    audio = audio.astype(np.float64)
    t = np.arange(len(audio)) / sr
    f0 = notes.midi_to_freq(midi)

    if kind == "quiet":
        audio = audio * 0.03
    elif kind == "very quiet":
        audio = audio * 0.006
    elif kind == "dc offset":
        audio = audio + 0.05
    elif kind == "strong hum":
        for harmonic in (1, 2, 3):
            audio += 0.15 / harmonic * np.sin(2 * np.pi * 50.0 * harmonic * t)
    elif kind == "big thump":
        start = int(0.2 * sr)
        length = int(0.03 * sr)
        thud = lowpass(rng.normal(0, 1, length), sr, 300.0)
        thud = thud / np.max(np.abs(thud)) * 6.0
        audio[start:start + length] += thud
    elif kind == "loud key thump":
        # low-frequency thud, much louder than the note itself
        start = int(0.2 * sr)
        length = int(0.03 * sr)
        thud = lowpass(rng.normal(0, 1, length), sr, 300.0)
        thud = thud / np.max(np.abs(thud)) * 2.0
        audio[start:start + length] += thud
    elif kind == "mains hum":
        for harmonic in (1, 2, 3):
            audio += 0.02 / harmonic * np.sin(2 * np.pi * 50.0 * harmonic * t)
    elif kind == "room noise":
        noise = lowpass(rng.normal(0, 1, len(audio)), sr, 1500.0)
        audio += 0.03 * noise / np.std(noise)
    elif kind == "dull tone":
        audio = lowpass(audio, sr, 3.5 * f0)
    elif kind == "released early":
        cut = int(0.5 * sr)
        fade = int(0.05 * sr)
        audio[cut:cut + fade] *= np.linspace(1.0, 0.0, fade)
        audio[cut + fade:] *= 0.0
        audio += rng.normal(0, 0.003, len(audio))
    elif kind == "sympathetic":
        for _ in range(6):
            freq = rng.uniform(100.0, 3000.0)
            audio += (rng.uniform(0.01, 0.03) * np.exp(-t / 1.5)
                      * np.sin(2 * np.pi * freq * t))

    return audio.astype(np.float32), sr


KINDS = ["quiet", "very quiet", "dc offset", "strong hum", "big thump",
         "loud key thump", "mains hum", "room noise", "dull tone",
         "released early", "sympathetic", "starts at once", "starts late",
         "short note", "laptop mic"]


def run_all(verbose_failures=8):
    failures = []
    for kind in KINDS:
        wrong = 0
        nothing = 0
        for midi in range(notes.PIANO_LOWEST_MIDI, notes.PIANO_HIGHEST_MIDI + 1):
            audio, sr = make_case(midi, kind, seed=midi)
            result = main.transcribe(audio, sr)
            if result is None:
                nothing += 1
                failures.append((kind, notes.midi_to_name(midi), "nothing"))
            elif result.midi != midi:
                wrong += 1
                failures.append((kind, notes.midi_to_name(midi), result.name))
        print("%-15s %2d wrong, %2d nothing  (of 88)" % (kind, wrong, nothing))
    print("total failures: %d of %d" % (len(failures), 88 * len(KINDS)))
    return failures


def test_stress():
    failures = run_all()
    assert len(failures) <= 0.02 * 88 * len(KINDS), failures[:20]


if __name__ == "__main__":
    all_failures = run_all()
    if len(all_failures) > 0:
        print()
        print("First failures:")
        for kind, expected, got in all_failures[:25]:
            print("  [%s] expected %s, got %s" % (kind, expected, got))