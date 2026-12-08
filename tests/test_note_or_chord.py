"""One note or several, on synthetic sounds.

Run with:   python tests/test_note_or_chord.py
        or: pytest tests/test_note_or_chord.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import main
import notes
from synth import synth_piano_note
from test_chords import make_chord


def test_single_notes_stay_single():
    wrong = []
    for midi in range(21, 109, 3):
        audio, sample_rate = synth_piano_note(midi, seed=midi)
        found = main.transcribe_auto(audio, sample_rate)
        if len(found) != 1 or found[0].midi != midi:
            wrong.append(notes.midi_to_name(midi))
    assert len(wrong) == 0, wrong


def test_chords_are_chords():
    wrong = []
    for root in range(40, 80, 3):
        audio, sample_rate = make_chord([root, root + 4, root + 7], seed=root)
        found = main.transcribe_auto(audio, sample_rate)
        if len(found) < 2:
            wrong.append(notes.midi_to_name(root))
    assert len(wrong) == 0, wrong


if __name__ == "__main__":
    test_single_notes_stay_single()
    test_chords_are_chords()
    print("note or chord tests passed")
