"""Conversions between frequency, MIDI numbers, note names and staff positions.

MIDI numbering: A4 = 69 = 440 Hz, middle C (C4) = 60.
The piano goes from A0 (MIDI 21, 27.5 Hz) to C8 (MIDI 108, 4186 Hz).
"""

import math

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# semitones above C for each natural note letter
LETTER_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

PIANO_LOWEST_MIDI = 21      # A0
PIANO_HIGHEST_MIDI = 108    # C8
MIDDLE_C_MIDI = 60
DEFAULT_A4 = 440.0

# Real pianos are tuned sharp in the top octaves ("stretch tuning"): the
# upper strings are pulled up because the stiff strings below them have
# partials that run sharp. A typical grand is a few cents sharp at C6 and
# 20 to 40 cents sharp at C8; small uprights and software pianos can be more.
# Naming a pitch by the nearest equal-temperament note would call a real B7
# (about 25 cents sharp) correctly, but a B7 that is 50 cents sharp would be
# called C8. The curve below is the expected sharpness, in cents, that is
# allowed for when choosing which key a frequency belongs to. It starts at
# C5 (MIDI 72) and grows quadratically to TREBLE_STRETCH_CENTS at C8.
STRETCH_START_MIDI = 72
TREBLE_STRETCH_CENTS = 30.0

# Staff numbers as MusicXML uses them: 1 is the top staff (treble clef),
# 2 is the bottom staff (bass clef).
TREBLE_STAFF = 1
BASS_STAFF = 2


def check_positive(value, label):
    """Raise ValueError unless value is a finite number above zero."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (label, value))
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError("%s must be positive and finite, got %r"
                         % (label, value))
    return number


def round_half_up(value):
    """Round to the nearest whole number, with .5 going up.

    Python's round() sends 2.5 to 2 (banker's rounding). For a pitch that
    sits exactly half way between two notes we want a fixed rule instead.
    """
    return int(math.floor(value + 0.5))


def freq_to_midi_float(freq, a4=DEFAULT_A4):
    """Frequency in Hz -> fractional MIDI number (A4 = 69)."""
    freq = check_positive(freq, "frequency")
    a4 = check_positive(a4, "A4 reference")
    return 69.0 + 12.0 * math.log2(freq / a4)


def midi_to_freq(midi, a4=DEFAULT_A4):
    """MIDI number (can be fractional) -> frequency in Hz."""
    a4 = check_positive(a4, "A4 reference")
    return a4 * 2.0 ** ((midi - 69.0) / 12.0)


def midi_to_name(midi):
    """Integer MIDI number -> name like 'C#4'."""
    midi = int(midi)
    name = NOTE_NAMES[midi % 12]
    octave = midi // 12 - 1
    return name + str(octave)


def name_to_midi(name):
    """Note name like 'C#4', 'Bb3' or 'a0' -> MIDI number."""
    text = str(name).strip()
    if len(text) < 2:
        raise ValueError("not a note name: %r" % name)
    letter = text[0].upper()
    if letter not in LETTER_SEMITONES:
        raise ValueError("not a note name: %r" % name)

    alter = 0
    index = 1
    while index < len(text) and text[index] in "#b":
        if text[index] == "#":
            alter = alter + 1
        else:
            alter = alter - 1
        index = index + 1
    try:
        octave = int(text[index:])
    except ValueError:
        raise ValueError("not a note name: %r" % name)
    return (octave + 1) * 12 + LETTER_SEMITONES[letter] + alter


def expected_stretch_cents(midi, treble_stretch=TREBLE_STRETCH_CENTS):
    """How many cents sharp a piano key is normally tuned (see above)."""
    if midi <= STRETCH_START_MIDI:
        return 0.0
    span = PIANO_HIGHEST_MIDI - STRETCH_START_MIDI
    position = (midi - STRETCH_START_MIDI) / float(span)
    if position > 1.0:
        position = 1.0
    return treble_stretch * position * position


def describe_frequency(freq, a4=DEFAULT_A4, treble_stretch=TREBLE_STRETCH_CENTS):
    """Return (midi, note_name, cents_off) for the key this frequency belongs to.

    The key is the one whose normally-stretched pitch is closest (see
    expected_stretch_cents), which only changes the answer in the top octaves
    and only for frequencies far from equal temperament. Pass
    treble_stretch=0 for plain equal temperament.

    cents_off is reported against plain equal temperament: how sharp (+) or
    flat (-) the frequency is compared to the exact pitch of that note.
    100 cents = 1 semitone.
    """
    midi_float = freq_to_midi_float(freq, a4)
    nearest = round_half_up(midi_float)
    midi = nearest
    if treble_stretch > 0.0 and midi_float > STRETCH_START_MIDI - 1:
        best_error = None
        for candidate in (nearest - 1, nearest, nearest + 1):
            target = candidate + expected_stretch_cents(
                candidate, treble_stretch) / 100.0
            error = abs(midi_float - target)
            if best_error is None or error < best_error:
                best_error = error
                midi = candidate
    cents = (midi_float - midi) * 100.0
    return midi, midi_to_name(midi), cents


def is_piano_note(midi):
    """True if the MIDI number is a key on an 88 key piano (A0 to C8)."""
    return PIANO_LOWEST_MIDI <= midi <= PIANO_HIGHEST_MIDI


def piano_range_hz(a4=DEFAULT_A4):
    """(lowest, highest) frequency of the piano's keys."""
    return (midi_to_freq(PIANO_LOWEST_MIDI, a4),
            midi_to_freq(PIANO_HIGHEST_MIDI, a4))


def midi_to_musicxml_pitch(midi):
    """MIDI number -> (step, alter, octave) as written in MusicXML.

    Black keys are spelled with sharps: 61 -> ('C', 1, 4). Choosing between
    sharp and flat spelling depends on the key signature, which a later
    stage of the transcriber has to decide.
    """
    midi = int(midi)
    name = NOTE_NAMES[midi % 12]
    step = name[0]
    alter = 0
    if len(name) == 2:
        alter = 1
    octave = midi // 12 - 1
    return step, alter, octave


def staff_for_midi(midi, split_midi=MIDDLE_C_MIDI):
    """Default staff for a note: treble from middle C upwards, else bass.

    This is only a starting rule. Real piano music crosses hands, so a
    later stage should assign notes to staves by following each hand's
    line, not only by pitch.
    """
    if midi >= split_midi:
        return TREBLE_STAFF
    return BASS_STAFF