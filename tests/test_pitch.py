"""Check the note prediction on synthetic piano notes.

Run with:   python tests/test_pitch.py     (prints a full report)
        or: pytest tests
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import notes
import main
from synth import synth_piano_note

# (label, keyword arguments for synth_piano_note)
CONDITIONS = [
    ("clean", {"noise_db": -60.0}),
    ("noisy", {"noise_db": -35.0}),
    ("laptop mic", {"noise_db": -40.0, "mic_highpass_hz": 80.0}),
]
DETUNES = [-15.0, 0.0, 15.0]


def run_all():
    """Returns a list of failures: (condition, note, detune, got)."""
    failures = []
    total = 0
    for label, options in CONDITIONS:
        condition_total = 0
        condition_fail = 0
        for midi in range(notes.PIANO_LOWEST_MIDI, notes.PIANO_HIGHEST_MIDI + 1):
            for detune in DETUNES:
                audio, sr = synth_piano_note(midi, detune_cents=detune,
                                             seed=midi, **options)
                result = main.transcribe(audio, sr)
                condition_total += 1
                if result is None:
                    got = "nothing"
                else:
                    got = result.name
                if result is None or result.midi != midi:
                    condition_fail += 1
                    failures.append((label, notes.midi_to_name(midi),
                                     detune, got))
        total += condition_total
        print("%-11s %3d / %3d correct" % (label,
              condition_total - condition_fail, condition_total))
    print("total       %3d / %3d correct" % (total - len(failures), total))
    return failures


def test_all_keys():
    failures = run_all()
    assert len(failures) == 0, failures


if __name__ == "__main__":
    all_failures = run_all()
    if len(all_failures) > 0:
        print()
        print("Failures:")
        for condition, name, detune, got in all_failures:
            print("  [%s] expected %s (%+.0f cents), got %s"
                  % (condition, name, detune, got))
    sys.exit(1 if all_failures else 0)
