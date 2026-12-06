"""Quiet high notes in a room with low-frequency rumble (as on a laptop mic).

Each note has two unison strings a few cents apart, so every partial is a
doublet, and the room adds hum-like tones far below the note. This is the
situation of a real G7 recording that was once read as G#0.

Run with:   python tests/test_quiet_high_notes.py
        or: pytest tests/test_quiet_high_notes.py
"""

import os
import sys
import numpy as np
import main
import notes

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


RUMBLE = ((51.8, 1.0), (65.2, 0.8), (72.7, 0.6), (138.1, 0.5), (103.5, 0.3))


def quiet_high_note(midi, seed, white=0.003, rumble=0.02, note_peak=0.05,
                    tau=0.12, doublet_cents=3.6):
    rng = np.random.default_rng(seed)
    sr = 44100
    f0 = notes.midi_to_freq(midi)
    t = np.arange(int(1.6 * sr)) / sr
    x = np.zeros(len(t))
    for cents in (-doublet_cents / 2.0, doublet_cents / 2.0):
        f = f0 * 2 ** (cents / 1200.0)
        x += 0.5 * np.exp(-t / tau) * np.sin(2 * np.pi * f * t
                                             + rng.uniform(0, 6.28))
        x += 0.05 * np.exp(-t / (tau / 2)) * np.sin(2 * np.pi * 2 * f * t
                                                    + rng.uniform(0, 6.28))
    x = note_peak * x / np.max(np.abs(x))
    thump = int(0.01 * sr)
    x[:thump] += rng.normal(0, note_peak * 0.5, thump)
    audio = np.concatenate([np.zeros(int(0.3 * sr)), x])
    tt = np.arange(len(audio)) / sr
    for freq, amp in RUMBLE:
        audio = audio + rumble * amp * np.sin(2 * np.pi * freq * tt
                                              + rng.uniform(0, 6.28))
    audio = audio + rng.normal(0, white, len(audio))
    return audio.astype(np.float32), sr


def run(first=84, last=108, seeds=4):
    bad = []
    total = 0
    for midi in range(first, last + 1):
        for seed in range(seeds):
            audio, sr = quiet_high_note(midi, midi * 10 + seed)
            result = main.transcribe(audio, sr)
            total += 1
            if result is None or result.midi != midi:
                got = "nothing"
                if result is not None:
                    got = result.name
                bad.append("%s->%s" % (notes.midi_to_name(midi), got))
    return bad, total


def test_quiet_high_notes():
    bad, total = run()
    assert len(bad) == 0, bad


if __name__ == "__main__":
    bad, total = run()
    print("quiet high notes C6-C8: %d / %d correct  %s"
          % (total - len(bad), total, ", ".join(bad[:10])))
