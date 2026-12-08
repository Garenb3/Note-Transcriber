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

import bisect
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
# An octave above a note found is the likeliest leftover of it (all 33 ghosts
# of this kind in the triad data scored 0.25 to 0.34).
MIN_RELATIVE_STRENGTH_OCTAVE = 0.25
# ... and its series must fit well: real doubled octaves scored 0.35 or more
# (median 0.53) in the synthetic chords, ghosts mostly less.
MIN_SCORE_OCTAVE = 0.4
# A note whose harmonic series fits the spectrum very well is real even when
# it is quiet next to the loudest note (high notes fade fast). Measured on
# 432 triads: every missed note found this way was real, no ghost scored 0.5.
STRONG_SCORE = 0.5
MIN_RELATIVE_STRENGTH_STRONG = 0.08
MIN_SCORE = 0.15
# A high note has few partials and fades fast, so it can be very quiet next
# to the first note. But a high peak that no found note explains is a new
# note: in the triad data 11 of 11 such candidates (score 0.15 or more, 5% of
# the first note's strength or more) were real, none were ghosts.
HIGH_NOTE_FREQ = 1000.0
HIGH_NOTE_MAX_SHARED = 0.3
MIN_RELATIVE_STRENGTH_HIGH = 0.05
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

# Octave check for low notes. The fundamental of a low piano note is weak, so
# its 2nd partial can win and the note is reported an octave too high. If
# the partials that only the lower octave would have (the odd ones, not
# explained by any note found) are mostly there, the lower octave is the
# note. Measured on 432 triads: it moved 87 of 102 octave-too-high notes
# and 4 of 467 correct ones.
OCTAVE_CHECK_MAX_FREQ = 400.0
OCTAVE_CHECK_MIN_PRESENT = 3
OCTAVE_CHECK_MIN_SHARE = 0.5
OCTAVE_CHECK_CENTS = 20.0
OCTAVE_CHECK_PARTIALS = 40
OCTAVE_CHECK_MAX_STEPS = 2

# Subharmonic check. A note reported by the search can really be a partial of
# a lower note (a ghost like G3 for a D#1 chord) or an octave of it. For
# each semitone note 2 to 8 times lower the partials are compared with the
# peaks within a few cents; a real note has most of its partials there, odd
# ones and even ones. Measured on 432 triads: it fired on 14 of 14 such
# ghosts and on none of the 3254 subharmonics of correct notes.
SUB_MAX_FREQ = 700.0
SUB_MAX_DIVISOR = 8
SUB_MIN_FREQ = 25.0
SUB_CENTS = 10.0
SUB_PARTIALS = 30
SUB_MIN_SUPPORT = 0.6
SUB_OFFSETS = (-15, -10, -5, 0, 5, 10, 15)
SUB_B_VALUES = (0.0, 1e-4, 3e-4, 6e-4)

# A note that is not related to a found note and whose partials are mostly
# its own (shared under HIGH_NOTE_MAX_SHARED) may be a bit quieter: it is not
# a leftover. This is how a softly played third of a chord is kept.
MIN_RELATIVE_STRENGTH_UNSHARED = 0.12
MIN_SCORE_UNSHARED = 0.2

# Partial ghosts. A loud partial of a played note can be taken for a note of
# its own, also when it was found BEFORE that note (a laptop microphone makes
# the 2nd partial far louder than the fundamental). So at the end every note
# that sits on a partial of a lower found note is checked again. Measured on
# 445 recorded chords and 280 synthetic ones:
#  - on the 2nd partial (octave) it needs the score of a real doubled octave
#    (MIN_SCORE_OCTAVE), on the 3rd or 4th partial GHOST_SCORE_LOW_PARTIAL
#  - from the 5th partial on, a ghost is one lonely peak that is weak next to
#    the lower note; really played notes had 3 or more peaks of their own
PARTIAL_GHOST_CENTS = 40.0
PARTIAL_GHOST_MAX_PARTIAL = 8
GHOST_SCORE_LOW_PARTIAL = 0.35
GHOST_HIGH_PARTIAL = 5
GHOST_HIGH_MAX_PEAKS = 1
GHOST_HIGH_MAX_STRENGTH = 0.3

# Very low chords are looked at a second time with a longer window (their
# notes are only about 2 Hz apart). The longer look wins if its notes explain
# clearly more of the peaks: on 95 low chords this picked a right answer
# every time one of the two looks had it.
LOW_CHORD_FREQ = 75.0
LOW_CHORD_EXPLAINED_CENTS = 8.0
LOW_CHORD_MIN_GAIN = 0.1

# Peaks weaker than this fraction of the strongest original peak are
# dropped after subtraction.
DROP_BELOW = 0.03

# One note or several? The chord search alone cannot tell: on two thirds of
# the single note recordings it reports extra notes made of leftovers and
# room noise. The better question is how much of the sound the partials of
# ONE note leave unexplained. Measured on 176 recorded single notes, 432
# recorded triads and 13 recorded chords, plus synthetic notes and chords:
# a single note leaves almost nothing (median 0%), a triad 10% or more.
# A peak belongs to a partial if it is this close to it (high partials get
# more room: the strings of one treble key are not exactly in tune).
SERIES_CENTS = 30.0
SERIES_CENTS_HIGH = 50.0
SERIES_HIGH_FREQ = 1000.0
# Peaks below this are not used as evidence of another note: mains hum and
# room rumble live there, and a real low note also has partials above it.
EVIDENCE_MIN_FREQ = 100.0
# Several notes if the unexplained peaks hold this share of all peaks and
# the loudest of them is this strong compared with the loudest peak.
MIN_UNEXPLAINED_SHARE = 0.08
MIN_UNEXPLAINED_LOUDEST = 0.15
# Low strings also vibrate along their length, which adds one loud tone that
# is not a partial. So under a low note one unexplained peak is not enough.
LOW_NOTE_FREQ = 150.0
MIN_UNEXPLAINED_REST = 0.03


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


def harmonic_ratio(freq, found):
    """2, 3 or 4 if freq is an octave, twelfth or double octave away from a
    note already found, otherwise 0 (octave wins when several apply)."""
    result = 0
    for other in found:
        ratio = freq / other.freq
        if ratio < 1.0:
            ratio = 1.0 / ratio
        for whole in (2, 3, 4):
            if abs(ratio - whole) / whole < 0.01:
                if result == 0 or whole == 2:
                    result = whole
    return result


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


def partial_freq(note, k):
    return note.freq * k * math.sqrt(1.0 + note.inharmonicity * k * k)


def on_partial_of(freq, note, cents):
    for k in range(1, OCTAVE_CHECK_PARTIALS + 1):
        offset = 1200.0 * math.log2(freq / partial_freq(note, k))
        if abs(offset) < cents:
            return True
        if offset < -cents:
            return False
    return False


def lower_octave_support(note, others, peaks):
    """(present, possible): of the odd partials of the note one octave lower
    that no found note explains, how many have a peak."""
    lower = notes_below(note)
    present = 0
    possible = 0
    for h in range(1, OCTAVE_CHECK_PARTIALS + 1, 2):
        freq = partial_freq(lower, h)
        if freq > peaks_top(peaks):
            break
        if on_partial_of(freq, note, 20.0):
            continue
        explained = False
        for other in others:
            if on_partial_of(freq, other, OCTAVE_CHECK_CENTS):
                explained = True
                break
        if explained:
            continue
        possible += 1
        for peak in peaks:
            if abs(1200.0 * math.log2(peak.freq / freq)) < OCTAVE_CHECK_CENTS:
                present += 1
                break
    return present, possible


class Lower:
    """The note one octave below (only what the check above needs)."""

    def __init__(self, note):
        self.freq = note.freq / 2.0
        # the upper note's fitted B is 4 times that of the octave below
        self.inharmonicity = note.inharmonicity / 4.0


def notes_below(note):
    return Lower(note)


def peaks_top(peaks):
    top = 0.0
    for peak in peaks:
        if peak.freq > top:
            top = peak.freq
    return top


def tight_support(freq, freqs, top_freq):
    """How well a semitone note at freq is supported by the peaks, as the
    smallest of three shares of its partials that have a peak within
    SUB_CENTS: all partials, the odd ones and the even ones. freqs is the
    sorted list of peak frequencies."""
    best = 0.0
    for offset in SUB_OFFSETS:
        base = freq * 2.0 ** (offset / 1200.0)
        for b in SUB_B_VALUES:
            expected = 0
            hit = 0
            odd_expected = 0
            odd_hit = 0
            even_expected = 0
            even_hit = 0
            for h in range(1, SUB_PARTIALS + 1):
                partial = base * h * math.sqrt(1.0 + b * h * h)
                if partial > top_freq:
                    break
                expected += 1
                low = partial * 2.0 ** (-SUB_CENTS / 1200.0)
                high = partial * 2.0 ** (SUB_CENTS / 1200.0)
                i = bisect.bisect_left(freqs, low)
                present = i < len(freqs) and freqs[i] <= high
                if h % 2 == 1:
                    odd_expected += 1
                    if present:
                        odd_hit += 1
                else:
                    even_expected += 1
                    if present:
                        even_hit += 1
                if present:
                    hit += 1
            if expected < 6 or even_expected == 0:
                continue
            support = min(hit / expected, odd_hit / odd_expected,
                          even_hit / even_expected)
            if support > best:
                best = support
    return best


def replace_by_subharmonic(found, peaks, a4):
    """Replace a note by a lower note whose partials explain the peaks."""
    if len(peaks) == 0:
        return found
    freqs = sorted([p.freq for p in peaks])
    top = freqs[-1]
    _, highest_freq = pitch.peak_totals(peaks)
    result = []
    for note in found:
        chosen = None
        best_support = 0.0
        if note.freq <= SUB_MAX_FREQ:
            for k in range(2, SUB_MAX_DIVISOR + 1):
                lower = note.freq / k
                if lower < SUB_MIN_FREQ:
                    break
                midi = int(round(12.0 * math.log2(lower / a4) + 69))
                semitone = a4 * 2.0 ** ((midi - 69) / 12.0)
                taken = False
                for other in found:
                    if other.midi == midi:
                        taken = True
                if taken:
                    continue
                support = tight_support(semitone, freqs, top)
                if support >= SUB_MIN_SUPPORT and support > best_support:
                    best_support = support
                    chosen = semitone
        if chosen is not None:
            note = pitch.build_result(chosen, note.confidence, peaks,
                                      highest_freq, a4)
        result.append(note)

    unique = []
    for note in result:
        duplicate = False
        for other in unique:
            if other.midi == note.midi:
                duplicate = True
        if not duplicate:
            unique.append(note)
    return unique


def move_down_an_octave(found, peaks, a4):
    """Replace notes that are really an octave (or two) lower."""
    _, highest_freq = pitch.peak_totals(peaks)
    result = []
    for note in found:
        for step in range(OCTAVE_CHECK_MAX_STEPS):
            if note.freq > OCTAVE_CHECK_MAX_FREQ or note.freq / 2.0 < 25.0:
                break
            others = []
            for other in found:
                if other is not note:
                    others.append(other)
            present, possible = lower_octave_support(note, others, peaks)
            if (present < OCTAVE_CHECK_MIN_PRESENT or possible == 0
                    or present < OCTAVE_CHECK_MIN_SHARE * possible):
                break
            note = pitch.build_result(note.freq / 2.0, note.confidence,
                                      peaks, highest_freq, a4)
        result.append(note)

    unique = []
    for note in result:
        duplicate = False
        for other in unique:
            if other.midi == note.midi:
                duplicate = True
        if not duplicate:
            unique.append(note)
    return unique


def peak_near(peaks, freq):
    """Amplitude of the loudest peak within 35 cents of freq (0 if none)."""
    best = 0.0
    for peak in peaks:
        if abs(1200.0 * math.log2(peak.freq / freq)) < 35.0:
            if peak.amp > best:
                best = peak.amp
    return best


def series_strength(note, peaks):
    total = 0.0
    for k in range(1, 20):
        total += peak_near(peaks, partial_freq(note, k))
    return total


def is_partial_ghost(note, lower, peaks, loudest):
    """True if note is only a partial of the lower note."""
    k = int(round(note.freq / lower.freq))
    if k < 2 or k > PARTIAL_GHOST_MAX_PARTIAL:
        return False
    cents = 1200.0 * math.log2(note.freq / partial_freq(lower, k))
    if abs(cents) >= PARTIAL_GHOST_CENTS:
        return False
    if k == 2:
        return note.confidence < MIN_SCORE_OCTAVE
    if k < GHOST_HIGH_PARTIAL:
        return note.confidence < GHOST_SCORE_LOW_PARTIAL

    own_peaks = 0
    for j in range(1, 9):
        if peak_near(peaks, partial_freq(note, j)) > 0.05 * loudest:
            own_peaks += 1
    if own_peaks > GHOST_HIGH_MAX_PEAKS:
        return False
    needed = GHOST_HIGH_MAX_STRENGTH * series_strength(lower, peaks)
    return series_strength(note, peaks) < needed


def remove_partial_ghosts(found, peaks, debug=False):
    loudest = 0.0
    for peak in peaks:
        if peak.amp > loudest:
            loudest = peak.amp
    result = []
    for note in found:
        ghost = False
        for lower in found:
            if lower.freq < note.freq:
                if is_partial_ghost(note, lower, peaks, loudest):
                    ghost = True
                    if debug:
                        print("  %s removed: it is a partial of %s"
                              % (note.name, lower.name))
                    break
        if not ghost:
            result.append(note)
    return result


def explained_share(found, peaks):
    """Share (0 to 1) of the peak amplitudes that lie on a partial of one of
    the notes in found."""
    total = 0.0
    explained = 0.0
    for peak in peaks:
        total += peak.amp
        for note in found:
            ratio = peak.freq / note.freq
            stretch = math.sqrt(1.0 + note.inharmonicity * ratio * ratio)
            k = int(round(ratio / stretch))
            if k < 1:
                k = 1
            cents = 1200.0 * math.log2(peak.freq / partial_freq(note, k))
            if abs(cents) < LOW_CHORD_EXPLAINED_CENTS:
                explained += peak.amp
                break
    if total <= 0.0:
        return 0.0
    return explained / total


def better_low_chord(first, second, freqs, magnitude):
    """Choose between the notes from the normal look (first) and from the
    longer look (second). freqs, magnitude: spectrum of the longer look."""
    if len(second) == 0:
        return first
    peaks = pitch.find_spectral_peaks(freqs, magnitude,
                                      pitch.COMB_PEAK_FLOOR_FACTOR)
    gain = explained_share(second, peaks) - explained_share(first, peaks)
    if gain > LOW_CHORD_MIN_GAIN:
        return second
    return first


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
                if harmonic_ratio(result.freq, found) == 2:
                    needed = MIN_RELATIVE_STRENGTH_OCTAVE
            elif score >= STRONG_SCORE:
                needed = MIN_RELATIVE_STRENGTH_STRONG
            if debug:
                print("  next note %s: score %.2f, strength %.2f of first "
                      "(needs %.2f)" % (result.name, score,
                                        strength / first_strength, needed))
            ghost = False
            if not is_harmonic_of_found(result.freq, found):
                shared = shared_amplitude(result, found)
                if (result.freq >= HIGH_NOTE_FREQ
                        and shared < HIGH_NOTE_MAX_SHARED
                        and needed > MIN_RELATIVE_STRENGTH_HIGH):
                    needed = MIN_RELATIVE_STRENGTH_HIGH
                if (shared < HIGH_NOTE_MAX_SHARED
                        and score >= MIN_SCORE_UNSHARED
                        and needed > MIN_RELATIVE_STRENGTH_UNSHARED):
                    needed = MIN_RELATIVE_STRENGTH_UNSHARED
                ghost = (shared >= MAX_SHARED_AMPLITUDE
                         and score < GHOST_MAX_SCORE)
                if debug and ghost:
                    print("    %s rejected: %.0f%% of its partials belong to "
                          "notes already found" % (result.name, 100 * shared))
            min_score = MIN_SCORE
            if len(found) >= NOTES_BEFORE_STRICT:
                min_score = MIN_SCORE_STRICT
            if (harmonic_ratio(result.freq, found) == 2
                    and min_score < MIN_SCORE_OCTAVE):
                min_score = MIN_SCORE_OCTAVE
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

    found = move_down_an_octave(found, first_peaks, a4)
    low_peaks = pitch.find_spectral_peaks(freqs, magnitude,
                                          pitch.COMB_PEAK_FLOOR_FACTOR)
    found = replace_by_subharmonic(found, low_peaks, a4)
    found = remove_partial_ghosts(found, low_peaks, debug)
    found.sort(key=lambda r: r.freq)
    return found


# ---------------------------------------------------------------------------
# One note or several?
# ---------------------------------------------------------------------------

def peaks_off_series(note, peaks):
    """The peaks that are not on any partial of note.

    The partials of a real string drift away from the formula, so each one
    is predicted from the last partial that was found.
    """
    on_series = [False] * len(peaks)
    top = peaks_top(peaks)
    b = note.inharmonicity
    last_h = 0
    last_freq = 0.0
    for h in range(1, 200):
        if last_h == 0:
            expected = partial_freq(note, h)
        else:
            stretch = math.sqrt((1.0 + b * h * h)
                                / (1.0 + b * last_h * last_h))
            expected = last_freq * h / last_h * stretch
        if expected > top * 1.05:
            break

        window = SERIES_CENTS
        if expected > SERIES_HIGH_FREQ:
            window = SERIES_CENTS_HIGH
        # never wide enough to reach the neighbouring partial
        spacing = 1200.0 * math.log2((h + 0.4) / h)
        if spacing < window:
            window = spacing

        closest = window
        for i in range(len(peaks)):
            cents = abs(1200.0 * math.log2(peaks[i].freq / expected))
            if cents < window:
                on_series[i] = True
                if cents < closest:
                    closest = cents
                    last_h = h
                    last_freq = peaks[i].freq

    result = []
    for i in range(len(peaks)):
        if not on_series[i]:
            result.append(peaks[i])
    return result


def sounds_like_several(note, peaks, debug=False):
    """True if the peaks hold more than the one note (a PitchResult from the
    single note detector) can explain.

    A note an octave (or a twelfth ...) above another one lies entirely on
    its partials, so such a pair is reported as one note.
    """
    if len(peaks) == 0:
        return False
    total = 0.0
    loudest = 0.0
    for peak in peaks:
        total += peak.amp
        if peak.amp > loudest:
            loudest = peak.amp

    unexplained = 0.0
    biggest = 0.0
    for peak in peaks_off_series(note, peaks):
        if peak.freq < EVIDENCE_MIN_FREQ:
            continue
        unexplained += peak.amp
        if peak.amp > biggest:
            biggest = peak.amp

    share = unexplained / total
    rest = (unexplained - biggest) / total
    if debug:
        print("  one note (%s) leaves %.0f%% of the peaks unexplained, the "
              "loudest of them %.0f%% of the loudest peak"
              % (note.name, 100 * share, 100 * biggest / loudest))
    if share <= MIN_UNEXPLAINED_SHARE:
        return False
    if biggest <= MIN_UNEXPLAINED_LOUDEST * loudest:
        return False
    if note.freq < LOW_NOTE_FREQ and rest <= MIN_UNEXPLAINED_REST:
        return False
    return True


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
