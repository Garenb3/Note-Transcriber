"""Chord detection tests on synthetic piano chords.

Run with:   python tests/test_chords.py
        or: pytest tests/test_chords.py
"""

import os
import random
import sys

import numpy as np

import chords
import notes
import main
from synth import synth_piano_note

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))


def make_chord(midi_list, seed=0, noise_db=-40.0, mic_highpass_hz=None):
    """Mix single synthetic notes into one recording."""
    rng = random.Random(seed)
    mix = None
    sr = 44100
    for midi in midi_list:
        audio, sr = synth_piano_note(midi, seed=seed * 100 + midi,
                                     noise_db=-90.0,
                                     mic_highpass_hz=mic_highpass_hz)
        audio = audio * rng.uniform(0.6, 1.0)
        if mix is None:
            mix = audio.astype(np.float64)
        else:
            mix = mix + audio
    nrng = np.random.default_rng(seed)
    mix = mix / np.max(np.abs(mix)) * 0.5
    mix = mix + nrng.normal(0, 0.5 * 10.0 ** (noise_db / 20.0), len(mix))
    return mix.astype(np.float32), sr


def triad_shapes():
    return {
        "major": (0, 4, 7),
        "minor": (0, 3, 7),
        "diminished": (0, 3, 6),
        "augmented": (0, 4, 8),
        "sus4": (0, 5, 7),
    }


def build_cases(per_group=40):
    """Random chords in several groups. Returns {group: [list of midi]}."""
    rng = random.Random(12345)
    groups = {}

    dyads = []
    while len(dyads) < per_group:
        low = rng.randint(36, 84)
        interval = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 16, 19])
        if low + interval <= 100:
            dyads.append([low, low + interval])
    groups["two notes"] = dyads

    shapes = list(triad_shapes().values())
    triads = []
    while len(triads) < per_group:
        root = rng.randint(36, 78)
        shape = rng.choice(shapes)
        inversion = rng.randint(0, 2)
        chord = []
        for step in shape:
            chord.append(root + step)
        for _ in range(inversion):
            chord[0] = chord[0] + 12
            chord.sort()
        triads.append(chord)
    groups["triads"] = triads

    sevenths = []
    shapes7 = [(0, 4, 7, 10), (0, 4, 7, 11), (0, 3, 7, 10), (0, 3, 6, 10)]
    while len(sevenths) < per_group:
        root = rng.randint(36, 72)
        shape = rng.choice(shapes7)
        chord = []
        for step in shape:
            chord.append(root + step)
        sevenths.append(chord)
    groups["four notes"] = sevenths

    two_hands = []
    while len(two_hands) < per_group:
        bass = rng.randint(36, 52)
        root = rng.randint(55, 70)
        shape = rng.choice(shapes)
        chord = [bass]
        for step in shape:
            chord.append(root + step)
        two_hands.append(chord)
    groups["bass + triad"] = two_hands

    # the root doubled an octave lower: the hardest case, because the
    # extra note shares all of its partials with the root above it
    doubled = []
    while len(doubled) < per_group:
        root = rng.randint(48, 72)
        shape = rng.choice(shapes)
        chord = [root - 12]
        for step in shape:
            chord.append(root + step)
        doubled.append(chord)
    groups["octave bass"] = doubled
    return groups


def evaluate(groups, **options):
    """Returns {group: (exact, total, extra_notes, missed_notes)}."""
    report = {}
    for group, chord_list in groups.items():
        exact = 0
        extra = 0
        missed = 0
        bad = []
        for index in range(len(chord_list)):
            expected = sorted(chord_list[index])
            audio, sr = make_chord(expected, seed=index + 1, **options)
            found = main.transcribe_chord(audio, sr)
            got = []
            for result in found:
                got.append(result.midi)
            got.sort()
            if got == expected:
                exact += 1
            else:
                for midi in got:
                    if midi not in expected:
                        extra += 1
                for midi in expected:
                    if midi not in got:
                        missed += 1
                bad.append((expected, got))
        report[group] = (exact, len(chord_list), extra, missed, bad)
    return report


def print_report(report, show_failures=6):
    for group, values in report.items():
        exact, total, extra, missed, bad = values
        print("%-13s %2d / %2d exact   (%d extra notes, %d missed notes)"
              % (group, exact, total, extra, missed))
    if show_failures > 0:
        print()
        for group, values in report.items():
            bad = values[4]
            for expected, got in bad[:show_failures]:
                print("  [%s] expected %s, got %s" % (
                    group,
                    " ".join([notes.midi_to_name(m) for m in expected]),
                    " ".join([notes.midi_to_name(m) for m in got])))


def test_chords():
    report = evaluate(build_cases(15))
    for group, values in report.items():
        if group == "octave bass":
            continue     # known limitation, see README
        exact, total = values[0], values[1]
        assert exact >= 0.8 * total, (group, values[4])


def test_naming():
    assert chords.name_chord([60, 64, 67]) == "C"
    assert chords.name_chord([57, 60, 64]) == "Am"
    assert chords.name_chord([64, 67, 72]) == "C/E"
    assert chords.name_chord([55, 59, 62, 65]) == "G7"
    assert chords.name_chord([60, 61]) is None


if __name__ == "__main__":
    print_report(evaluate(build_cases(40)))
