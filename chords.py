"""Chord detection: several notes sounding at the same time.

Method (detect and subtract):
  1. find the best single note in the list of spectral peaks
  2. remove that note's harmonic series from the peaks
  3. repeat on what is left, until nothing convincing remains

The tricky part is that notes share partials. In a C major chord the 3rd
partial of C is the 2nd partial of G. If we deleted every matched peak, G
would lose some of its evidence. So instead of deleting a matched peak we
only take away the part of it that the found note can explain: its own
amplitude is estimated from the neighbouring partials of that note, and
whatever is left over stays in the list for the next note.
"""

import math

import notes
import pitch

MAX_NOTES = 6

# For a single note we prefer the lower of two near-equal candidates. In a
# chord that rule picks "ghost" notes an octave below a real one (the lower
# octave explains the 2nd and 3rd partials of the chord too), so here the
# best score simply wins.
TIE_MARGIN = 0.0

# A new note must be at least this strong compared with the first one
# (strength = sum of the amplitudes of its partials still in the list).
MIN_RELATIVE_STRENGTH = 0.15
# A note that sits exactly on a harmonic of a note we already found
# (octave, twelfth ...) is much more likely to be a leftover of that note
# than a real extra note, so it has to be stronger to be accepted.
MIN_RELATIVE_STRENGTH_HARMONIC = 0.25
# A note whose harmonic series fits the spectrum very well is real even when
# it is quiet next to the loudest note (high notes fade fast). Measured on
# 432 triads: every missed note found this way was real, no ghost scored 0.5.
STRONG_SCORE = 0.5
MIN_RELATIVE_STRENGTH_STRONG = 0.08
MIN_SCORE = 0.15
# From the fourth note on, the evidence has to be better: leftovers of the
# notes already found are the usual source of extra notes (they scored 0.27
# or less in 90% of the cases, real notes much higher).
NOTES_BEFORE_STRICT = 3
MIN_SCORE_STRICT = 0.3
# How many leftovers that are not real notes we remove before giving up.
MAX_REJECTED_IN_A_ROW = 2
# How many times a note already found may come up again before we stop.
MAX_REPEATS = 6

# A "ghost" note is one whose partials all coincide with partials of notes
# already found (partials of different notes can line up and look like a
# note of their own). Measured on 432 triads: half of the ghosts had 50% or
# more of their partial energy explained by earlier notes, real notes
# almost never (median 6%).
MAX_SHARED_AMPLITUDE = 0.5
# ... and its score is also weak (ghosts: 90% under 0.26, real notes: median 0.42).
GHOST_MAX_SCORE = 0.3
SHARED_PARTIAL_CENTS = 30.0
MAX_SHARED_HARMONIC = 60

# Peaks weaker than this fraction of the strongest original peak are
# dropped after subtraction.
DROP_BELOW = 0.03


class Peak:
    """Local copy of a spectral peak whose amplitude we can reduce."""

    def __init__(self, freq, amp):
        self.freq = freq
        self.amp = amp


def copy_peaks(peaks):
    result = []
    for peak in peaks:
        result.append(Peak(peak.freq, peak.amp))
    return result


def own_amplitude(h, amp_by_harmonic):
    """How much of partial h belongs to the note itself.

    Estimated from the neighbouring partials of the same note, because a
    partial that is much louder than both neighbours probably has another
    note's partial added on top of it.
    """
    amp = amp_by_harmonic[h]
    if h == 1:
        return amp

    # Low notes often have a weak fundamental, which makes the 2nd partial
    # look much too loud compared with its neighbour. That is the note's
    # own shape, not a second note an octave higher, so leave it alone.
    if h == 2:
        first = 0.0
        if 1 in amp_by_harmonic:
            first = amp_by_harmonic[1]
        if first < 0.5 * amp:
            return amp

    neighbours = []
    if (h - 1) in amp_by_harmonic:
        neighbours.append(amp_by_harmonic[h - 1])
    if (h + 1) in amp_by_harmonic:
        neighbours.append(amp_by_harmonic[h + 1])

    if len(neighbours) == 0:
        return amp
    if len(neighbours) == 1:
        if neighbours[0] < amp:
            return neighbours[0]
        return amp
    average = (neighbours[0] + neighbours[1]) / 2.0
    if average < amp:
        return average
    return amp


def subtract_note(peaks, f0, b, highest_freq, floor):
    """Remove one note's share from the peaks. Returns the remaining peaks."""
    matches, expected = pitch.match_harmonics(f0, peaks, b + 2e-4, 25.0,
                                              highest_freq)
    amp_by_harmonic = {}
    for h, peak in matches:
        amp_by_harmonic[h] = peak.amp

    # work out every reduction first, then apply, so that the estimate for
    # one partial is not changed by the reduction of its neighbour
    reductions = []
    for h, peak in matches:
        reductions.append((peak, own_amplitude(h, amp_by_harmonic)))
    for peak, amount in reductions:
        peak.amp = peak.amp - amount

    remaining = []
    for peak in peaks:
        if peak.amp >= floor:
            remaining.append(peak)
    return remaining


def strength_of(result):
    total = 0.0
    for h, peak in result.partials:
        total += peak.amp
    return total


def is_harmonic_of_found(freq, found):
    """True if freq is an octave, twelfth or double octave (ratio 2, 3 or 4)
    above or below a note that was already found.

    Only these are checked. At larger ratios (the 9th harmonic, say) a
    loose tolerance would cover a large share of all possible notes.
    """
    for other in found:
        ratio = freq / other.freq
        if ratio < 1.0:
            ratio = 1.0 / ratio
        for whole in (2, 3, 4):
            if abs(ratio - whole) / whole < 0.01:
                return True
    return False


def shared_amplitude(result, found):
    """Share (0 to 1) of the matched partial energy of result that sits on a
    partial of one of the notes in found."""
    total = 0.0
    shared = 0.0
    for h, peak in result.partials:
        total += peak.amp
        on_other = False
        for other in found:
            for k in range(1, MAX_SHARED_HARMONIC + 1):
                expected = other.freq * k   # other.freq is the true f0
                expected = expected * (1.0 + other.inharmonicity * k * k) ** 0.5
                cents = 1200.0 * math.log2(peak.freq / expected)
                if abs(cents) < SHARED_PARTIAL_CENTS:
                    on_other = True
                    break
                if cents < -SHARED_PARTIAL_CENTS:
                    break
            if on_other:
                break
        if on_other:
            shared += peak.amp
    if total <= 0.0:
        return 0.0
    return shared / total


def detect_chord(freqs, magnitude, a4=440.0, max_notes=MAX_NOTES,
                 debug=False):
    """Find all notes in a spectrum. Returns a list of PitchResult objects,
    lowest note first (empty list if nothing was found)."""
    first_peaks = pitch.find_spectral_peaks(freqs, magnitude)
    if len(first_peaks) == 0:
        return []

    peaks = copy_peaks(first_peaks)
    strongest_original = 0.0
    for peak in peaks:
        if peak.amp > strongest_original:
            strongest_original = peak.amp
    floor = DROP_BELOW * strongest_original

    found = []
    first_strength = 0.0
    rejected_in_a_row = 0
    repeats = 0
    while len(found) < max_notes and len(peaks) > 0:
        total_amp, highest_freq = pitch.peak_totals(peaks)
        f0_guess, score = pitch.search_fundamental(peaks, total_amp,
                                                   highest_freq,
                                                   tie_margin=TIE_MARGIN,
                                                   chord_mode=True)
        if f0_guess is None:
            break

        result = pitch.build_result(f0_guess, score, peaks, highest_freq, a4)
        strength = strength_of(result)

        # The same note again is the part of it that the subtraction left
        # behind. Remove it, without it counting as a failed attempt (it
        # used up the attempts that real quiet notes needed).
        again = False
        for other in found:
            if other.midi == result.midi:
                again = True
        if again:
            repeats += 1
            if repeats > MAX_REPEATS:
                break
            peaks = subtract_note(peaks, result.freq, result.inharmonicity,
                                  highest_freq, floor)
            continue

        if len(found) == 0:
            first_strength = strength
        else:
            needed = MIN_RELATIVE_STRENGTH
            if is_harmonic_of_found(result.freq, found):
                needed = MIN_RELATIVE_STRENGTH_HARMONIC
            elif score >= STRONG_SCORE:
                needed = MIN_RELATIVE_STRENGTH_STRONG
            if debug:
                print("  next note %s: score %.2f, strength %.2f of first "
                      "(needs %.2f)" % (result.name, score,
                                        strength / first_strength, needed))
            ghost = False
            if needed != MIN_RELATIVE_STRENGTH_HARMONIC:
                shared = shared_amplitude(result, found)
                ghost = (shared >= MAX_SHARED_AMPLITUDE
                         and score < GHOST_MAX_SCORE)
                if debug and ghost:
                    print("    %s rejected: %.0f%% of its partials belong to "
                          "notes already found" % (result.name, 100 * shared))
            min_score = MIN_SCORE
            if len(found) >= NOTES_BEFORE_STRICT:
                min_score = MIN_SCORE_STRICT
            if ghost or score < min_score or strength < needed * first_strength:
                # Not a real note, but it may be a leftover that hides a
                # real one behind it. Remove it and look once or twice more.
                rejected_in_a_row += 1
                if rejected_in_a_row > MAX_REJECTED_IN_A_ROW:
                    break
                peaks = subtract_note(peaks, result.freq,
                                      result.inharmonicity, highest_freq,
                                      floor)
                continue
        rejected_in_a_row = 0

        already_found = False
        for other in found:
            if other.midi == result.midi:
                already_found = True
        if not already_found:
            found.append(result)

        peaks = subtract_note(peaks, result.freq, result.inharmonicity,
                              highest_freq, floor)

    found.sort(key=lambda r: r.freq)
    return found


# ---------------------------------------------------------------------------
# Naming a chord from its notes
# ---------------------------------------------------------------------------

# (suffix, semitones above the root)
CHORD_TYPES = [
    ("", (0, 4, 7)),
    ("m", (0, 3, 7)),
    ("dim", (0, 3, 6)),
    ("aug", (0, 4, 8)),
    ("sus2", (0, 2, 7)),
    ("sus4", (0, 5, 7)),
    ("7", (0, 4, 7, 10)),
    ("maj7", (0, 4, 7, 11)),
    ("m7", (0, 3, 7, 10)),
    ("m7b5", (0, 3, 6, 10)),
    ("dim7", (0, 3, 6, 9)),
    ("6", (0, 4, 7, 9)),
    ("m6", (0, 3, 7, 9)),
    ("5", (0, 7)),
]


def name_chord(midi_numbers):
    """Name a chord such as 'C', 'Am', 'G7' or 'C/E'. None if unknown."""
    if len(midi_numbers) < 2:
        return None

    lowest = min(midi_numbers)
    bass_class = lowest % 12
    classes = []
    for midi in midi_numbers:
        if (midi % 12) not in classes:
            classes.append(midi % 12)

    # try the bass note as the root first, then the other notes
    roots = [bass_class]
    for pitch_class in classes:
        if pitch_class != bass_class:
            roots.append(pitch_class)

    for root in roots:
        intervals = []
        for pitch_class in classes:
            intervals.append((pitch_class - root) % 12)
        intervals.sort()
        for suffix, shape in CHORD_TYPES:
            if tuple(intervals) == shape:
                name = notes.NOTE_NAMES[root] + suffix
                if root != bass_class:
                    name = name + "/" + notes.NOTE_NAMES[bass_class]
                return name
    return None
