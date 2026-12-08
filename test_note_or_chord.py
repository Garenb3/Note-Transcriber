"""Check that single notes are reported as notes and chords as chords.

    python test_note_or_chord.py

Uses every recording in Recordings/Notes and Recordings/Chords. A single
note must come out as exactly that note, a chord as two or more notes (which
notes a chord has is checked by test_chord_dataset.py). Only the wrong
recordings are printed.
"""

from pathlib import Path

import audio_io
import main

NOTES_FOLDER = Path("Recordings/Notes")
CHORDS_FOLDER = Path("Recordings/Chords")


def names_of(found):
    names = []
    for result in found:
        names.append(result.name)
    if len(names) == 0:
        return "nothing"
    return " ".join(names)


def test():
    notes_right = 0
    notes_total = 0
    for wav in sorted(NOTES_FOLDER.glob("*/*.wav")):
        audio, sample_rate = audio_io.load_file(wav)
        found = main.transcribe_auto(audio, sample_rate)
        notes_total += 1
        if names_of(found) == wav.stem:
            notes_right += 1
        else:
            print("WRONG %-40s got %s" % (wav, names_of(found)))

    chords_right = 0
    chords_total = 0
    for wav in sorted(CHORDS_FOLDER.glob("**/*.wav")):
        audio, sample_rate = audio_io.load_file(wav)
        found = main.transcribe_auto(audio, sample_rate)
        chords_total += 1
        if len(found) >= 2:
            chords_right += 1
        else:
            print("WRONG %-40s got %s" % (wav, names_of(found)))

    print()
    print("single notes: %d / %d correct" % (notes_right, notes_total))
    print("chords:       %d / %d recognised as chords" % (chords_right,
                                                          chords_total))


if __name__ == "__main__":
    test()
