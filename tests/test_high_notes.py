"""Single notes in the top octaves (C7 to C8) under realistic problems.

Real high notes have only one or two visible partials, die away quickly,
are often tuned sharp (stretch tuning), and sit in a room with noise,
reverb and other strings ringing along.

Run with:   python tests/test_high_notes.py
        or: pytest tests/test_high_notes.py
"""

import os
import sys

import numpy as np
from scipy import signal
import main
import notes

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


FIRST_MIDI = 96      # C7
LAST_MIDI = 108      # C8
SEEDS = 3


def make_high_note(midi, seed, partials=3, lowpass_hz=None, noise=0.003,
                   stretch_cents=0.0, reverb=False, sympathetic=False,
                   tau=0.4):
    rng = np.random.default_rng(seed)
    sr = 44100
    f0 = notes.midi_to_freq(midi + stretch_cents / 100.0)
    b = 1e-3 * np.exp((midi - 96) / 12.0)
    t = np.arange(int(1.5 * sr)) / sr
    note = np.zeros(len(t))

    for h in range(1, partials + 1):
        freq = f0 * h * np.sqrt(1 + b * h * h)
        if freq > 0.45 * sr:
            break
        if h == 1:
            amp = 1.0
        else:
            amp = rng.uniform(0.1, 0.5)
        amp = amp / h
        note += (amp * np.exp(-t / (tau / h))
                 * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28)))

    if sympathetic:
        for k in range(8):
            freq = rng.uniform(200, 2500)
            note += (rng.uniform(0.02, 0.08) * np.exp(-t / 1.2)
                     * np.sin(2 * np.pi * freq * t))

    note = 0.4 * note / np.max(np.abs(note))
    thump_length = int(0.01 * sr)
    note[:thump_length] += rng.normal(0, 0.3, thump_length)

    if lowpass_hz is not None:
        sos = signal.butter(4, lowpass_hz, btype="lowpass", fs=sr,
                            output="sos")
        note = signal.sosfilt(sos, note)

    if reverb:
        ir_t = np.arange(int(0.4 * sr)) / sr
        ir = rng.normal(0, 1, len(ir_t)) * np.exp(-ir_t / 0.08)
        ir[0] = 1.0
        note = signal.fftconvolve(note, ir * 0.15)[:len(note)] + note
        note = 0.4 * note / np.max(np.abs(note))

    audio = np.concatenate([np.zeros(int(0.2 * sr)), note])
    audio = audio + rng.normal(0, noise, len(audio))
    return audio.astype(np.float32), sr


CONDITIONS = [
    ("one partial only", {"partials": 1}),
    ("two partials, mic cuts above 4 kHz", {"partials": 2, "lowpass_hz": 4000}
     ),
    ("tuned 25 cents sharp", {"stretch_cents": 25.0}),
    ("loud room noise", {"noise": 0.02}),
    ("reverb", {"reverb": True}),
    ("other strings ringing", {"sympathetic": True}),
    ("noise + reverb + ringing", {"noise": 0.01, "reverb": True,
                                  "sympathetic": True}),
]

# Everything at once with a single visible partial. A string ringing at
# exactly half the frequency cannot be told apart from the real note, so a
# few failures are expected here. Reported, not asserted.
HARDEST = ("everything at once, one partial",
           {"partials": 1, "noise": 0.01, "reverb": True,
            "sympathetic": True, "stretch_cents": 25.0})


def run_condition(options):
    bad = []
    total = 0
    for midi in range(FIRST_MIDI, LAST_MIDI + 1):
        for seed in range(SEEDS):
            audio, sr = make_high_note(midi, midi * 10 + seed, **options)
            result = main.transcribe(audio, sr)
            total += 1
            if result is None or result.midi != midi:
                got = "nothing"
                if result is not None:
                    got = result.name
                bad.append("%s->%s" % (notes.midi_to_name(midi), got))
    return bad, total


def test_high_notes():
    for label, options in CONDITIONS:
        bad, total = run_condition(options)
        assert len(bad) == 0, (label, bad)


if __name__ == "__main__":
    for label, options in CONDITIONS + [HARDEST]:
        bad, total = run_condition(options)
        print("%-36s %2d / %2d correct  %s" % (label, total - len(bad), total,
                                               ", ".join(bad[:8])))
