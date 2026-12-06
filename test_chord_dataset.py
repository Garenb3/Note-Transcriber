"""Check the triad dataset automatically.

    python test_chord_dataset.py
    python test_chord_dataset.py --limit 40
    python test_chord_dataset.py --csv Recordings/Chords/triads.csv

Every recording in Recordings/Chords/piano_triads is transcribed with the
chord detector and compared with what it should contain. The expected notes
come from triads.csv when it is found, otherwise from the file name
(Bb_maj_7_0.wav = B-flat major triad, octave 7; Gs = G sharp), in which case only
the note names (without octave) are compared.

Only the wrong recordings get debug output. It is written to
chord_failures.txt; the console shows a summary.
"""

import argparse
import contextlib
import csv
import io
import re
from pathlib import Path

import audio_io
import main
import notes

DEFAULT_FOLDER = Path("Recordings/Chords/piano_triads")
FAILURES_FILE = "chord_failures.txt"

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
LETTER_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITY_INTERVALS = {
    "maj": [0, 4, 7],
    "major": [0, 4, 7],
    "min": [0, 3, 7],
    "minor": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
}


def pitch_class(letter, accidental):
    value = LETTER_SEMITONE[letter]
    if accidental == "#":
        value += 1
    elif accidental == "b":
        value -= 1
    return value % 12


# The dataset counts octaves one higher than the usual convention (its
# C_3 is the middle C that is normally called C4 ... checked on the
# measured frequencies: its G#_4 sounds at 207 Hz, which is G#3).
DATASET_OCTAVE_OFFSET = -1


def parse_csv_note(cell):
    """'Cs_2' -> (1, octave), 'Bb_3' -> (10, octave). None if not a note."""
    match = re.fullmatch(r"([A-G])([sb#]?)_(-?\d+)", cell.strip())
    if match is None:
        return None
    accidental = match.group(2)
    if accidental == "s":
        accidental = "#"
    octave = int(match.group(3)) + DATASET_OCTAVE_OFFSET
    return (pitch_class(match.group(1), accidental), octave)


def parse_notes(text):
    """'C4 E4 G4', 'C#, E, G' or 'Bb3-D4-F4' -> list of (pitch class, octave
    or None), no duplicates."""
    found = []
    for match in re.finditer(r"([A-G])([#b]?)(-?\d+)?", text):
        pc = pitch_class(match.group(1), match.group(2))
        octave = None
        if match.group(3) is not None:
            octave = int(match.group(3))
        item = (pc, octave)
        if item not in found:
            found.append(item)
    return found


def notes_from_filename(stem):
    """Bb_maj_7_0 -> pitch classes of the triad (octave is not known for the
    upper notes, so it is left out)."""
    parts = stem.split("_")
    if len(parts) < 2 or parts[1].lower() not in QUALITY_INTERVALS:
        return None
    # the dataset writes a sharp as "s" (Gs = G sharp) and a flat as "b"
    root_name = parts[0].replace("s", "#")
    root = parse_notes(root_name)
    if len(root) == 0:
        return None
    result = []
    for step in QUALITY_INTERVALS[parts[1].lower()]:
        result.append(((root[0][0] + step) % 12, None))
    return result


def load_csv(path, wav_stems):
    """Map file stem -> expected notes. The file column is the cell that
    equals a wav name; every other cell is searched for note names."""
    expected = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    for row in rows:
        stem = None
        others = []
        for cell in row:
            cleaned = cell.strip()
            if cleaned.lower().endswith(".wav"):
                cleaned = cleaned[:-4]
            cleaned = cleaned.replace("\\", "/").split("/")[-1]
            if stem is None and cleaned in wav_stems:
                stem = cleaned
            else:
                others.append(cell)
        if stem is None:
            continue
        wanted = []
        for cell in others:
            item = parse_csv_note(cell)
            if item is not None and item not in wanted:
                wanted.append(item)
        if len(wanted) == 0:
            wanted = parse_notes(" ".join(others))
        if len(wanted) > 0:
            expected[stem] = wanted
    return expected


def octaves_impossible(expected):
    """True if the octaves in the csv cannot belong to a triad: the notes of
    a triad (in any inversion) span at most 9 semitones. The dataset csv has
    a few of these (F_dim_3_0 is listed as F2 G#2 B3 but B belongs above G#,
    so B2), so such rows are compared by note name only."""
    midis = []
    for pc, octave in expected:
        if octave is None:
            return False
        midis.append(octave * 12 + pc)
    return max(midis) - min(midis) > 9


def find_csv(folder):
    for place in (folder, folder.parent, Path(".")):
        for name in ("triads.csv", "Triads.csv"):
            if (place / name).is_file():
                return place / name
    return None


def describe(items):
    names = []
    for pc, octave in items:
        if octave is None:
            names.append(NOTE_NAMES[pc])
        else:
            names.append("%s%d" % (NOTE_NAMES[pc], octave))
    return " ".join(names)


def same_notes(expected, found):
    """Compare with octaves when every expected note has one, else by name."""
    with_octave = True
    for pc, octave in expected:
        if octave is None:
            with_octave = False
    wanted = set()
    for pc, octave in expected:
        if with_octave:
            wanted.add((pc, octave))
        else:
            wanted.add((pc, None))
    got = set()
    for result in found:
        pc = result.midi % 12
        octave = result.midi // 12 - 1
        if with_octave:
            got.add((pc, octave))
        else:
            got.add((pc, None))
    return wanted == got


def write_debug(out, stem, expected, found, audio, sample_rate):
    out.write("=" * 70 + "\n")
    out.write("%s\n" % stem)
    out.write("Expected: %s\n" % describe(expected))
    if len(found) == 0:
        out.write("Got:      nothing\n")
    else:
        names = []
        for result in found:
            names.append("%s (%.1f Hz, %+.0f cents)" % (result.name,
                                                        result.freq,
                                                        result.cents))
        out.write("Got:      %s\n" % ", ".join(names))
    out.write("Onset found: %s\n" % main.has_onset(audio, sample_rate))
    out.write("\n--- chord detector debug ---\n")
    # transcribe_chord prints its debug information, so catch it
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        main.transcribe_chord(audio, sample_rate, debug=True)
    out.write(captured.getvalue())
    out.write("\n")


def test(folder=DEFAULT_FOLDER, csv_path=None, limit=None):
    wavs = sorted(Path(folder).glob("*.wav"))
    if len(wavs) == 0:
        print("No wav files in %s" % folder)
        return 1
    stems = set()
    for wav in wavs:
        stems.add(wav.stem)

    if csv_path is None:
        csv_path = find_csv(Path(folder))
    table = {}
    if csv_path is not None:
        table = load_csv(csv_path, stems)
        print("Expected notes from %s (%d rows matched)" % (csv_path,
                                                            len(table)))
    else:
        print("triads.csv not found: expected notes come from the file names "
              "(note names only, no octave check)")

    if limit:
        wavs = wavs[:limit]

    checked = 0
    wrong = 0
    skipped = 0
    impossible = 0
    # by chord quality, so a weak spot shows up at a glance
    per_group = {}
    with open(FAILURES_FILE, "w") as out:
        for wav in wavs:
            expected = table.get(wav.stem)
            if expected is None:
                expected = notes_from_filename(wav.stem)
            if expected is None:
                skipped += 1
                continue
            if octaves_impossible(expected):
                impossible += 1
                expected = [(pc, None) for pc, octave in expected]

            audio, sample_rate = audio_io.load_file(wav)
            found = main.transcribe_chord(audio, sample_rate)
            checked += 1

            parts = wav.stem.split("_")
            group = parts[1] if len(parts) > 1 else "?"
            if group not in per_group:
                per_group[group] = [0, 0]
            per_group[group][1] += 1

            if same_notes(expected, found):
                per_group[group][0] += 1
            else:
                wrong += 1
                write_debug(out, wav.stem, expected, found, audio,
                            sample_rate)
                got = " ".join([r.name for r in found]) or "nothing"
                print("WRONG %-16s expected %-12s got %s"
                      % (wav.stem, describe(expected), got))

    print()
    print("%d / %d correct" % (checked - wrong, checked))
    for group in sorted(per_group):
        right, total = per_group[group]
        print("  %-6s %d / %d" % (group, right, total))
    if impossible > 0:
        print("%d csv rows have octaves no triad can have: compared by note "
              "name only" % impossible)
    if skipped > 0:
        print("%d files skipped (no expected notes known)" % skipped)
    if wrong > 0:
        print("Debug information of the wrong ones: %s" % FAILURES_FILE)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the triad dataset")
    parser.add_argument("--folder", default=str(DEFAULT_FOLDER))
    parser.add_argument("--csv", default=None, help="path to triads.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="only check the first N recordings")
    args = parser.parse_args()
    csv_given = None
    if args.csv:
        csv_given = Path(args.csv)
    test(Path(args.folder), csv_given, args.limit)
