"""Pitch detection from a magnitude spectrum.

Idea: a piano note is a stack of partials at roughly 1x, 2x, 3x ... the
fundamental. The fundamental itself can be very weak (low notes, small
speakers, laptop microphones), so instead of just taking the loudest peak
we try several guesses for the fundamental and pick the one whose
harmonic series explains the peaks we actually see.

Piano strings are slightly "stiff", so partial h sits a little above
h * f0. The exact position is  f0 * h * sqrt(1 + B * h * h)  where B is
the inharmonicity. We allow for that when matching.

Entry points
  detect_note(freqs, magnitude)                  one note, or None
  detect_pitches(freqs, magnitude, max_notes=N)  a list of notes

Both take the spectrum of ONE moment or one segment (see spectrum.py).
Splitting a long recording into such segments is the caller's job.

Scores are "harmonic scores" between 0 and 1: how much of the spectrum the
harmonic series of a candidate explains. They are not probabilities and
have not been calibrated on real recordings.
"""

import math

import numpy as np
from scipy import ndimage, signal

import notes
import spectrum

# Candidate fundamentals may lie a little outside the piano (A0 to C8) so a
# slightly flat A0 or sharp C8 is still found. Peaks outside this range are
# kept in the peak list: they can be partials of an in-range note.
MIN_FREQ = 25.0
MAX_FREQ = 4500.0
PEAK_BAND_MAX = 10000.0   # highest partial we look at
MIN_PEAK_RELATIVE = 0.03  # ignore peaks under 3% of the loudest one
STRONGEST_PEAKS_TO_TRY = 6
# A peak only counts if it stands this many times above the local noise
# floor, taken as the median of the spectrum within +-FLOOR_WINDOW_HZ. Room
# noise makes hundreds of small bumps; without this check a search for a
# harmonic series always finds one among them (a real A7 recording was read
# as F#2 for that reason). Plain noise reaches about 3 times its median.
PEAK_FLOOR_FACTOR = 5.0
# The comb search (low notes) accepts weaker peaks: a regular series of
# peaks is itself strong evidence, so each single peak needs less of it.
COMB_PEAK_FLOOR_FACTOR = 3.0
FLOOR_WINDOW_HZ = 300.0
# Peaks closer than this are one partial, not two notes: a piano note has 2 or
# 3 strings tuned a few cents apart, and each partial then shows up as a
# doublet. Neighbouring piano notes are 100 cents apart, so merging at 15
# cents never hides a real note.
MERGE_PEAKS_CENTS = 15.0
MAX_DIVISOR = 6           # a peak may be partial 1..6 of the fundamental
# How many partials of a candidate are checked. 10 is the value with no
# failures in any test suite. Larger values (16) let a low note whose
# strongest partials are above the 10th be found, but they also let steady
# mains hum (50 / 60 Hz and its harmonics) win over a weak low note, and
# they hurt chord detection. A bass note that comes out an octave too high
# on your piano is the sign to try MAX_HARMONICS 16 together with
# MAX_DIVISOR 12 and STRONGEST_PEAKS_TO_TRY 10, and then re-run all tests.
MAX_HARMONICS = 10
MATCH_TOLERANCE_CENTS = 40.0
MIN_MATCHED_PARTIALS = 3  # single note mode, see score_candidate
MATCH_B_MAX = 5e-4        # allowed stretch while matching candidates

# Above this frequency a piano's fundamental is normally clearly visible
# in the spectrum. Below it, laptop microphones and speakers often hide it,
# so a missing fundamental is allowed there.
FUNDAMENTAL_REQUIRED_ABOVE_HZ = 300.0
# In a chord the "ghost note an octave too low" problem reaches lower down.
CHORD_FUNDAMENTAL_REQUIRED_ABOVE_HZ = 100.0
# The fundamental should be at least this fraction of the strongest partial.
FUNDAMENTAL_MIN_RATIO = 0.2
# Octave policy: the odd harmonics (1, 3, 5 ...) of a candidate must carry
# at least this fraction of the amplitude of its even harmonics. The even
# harmonics of the octave below a real note are exactly that note's
# harmonics, so only the odd ones prove a lower note is really there. A
# genuine missing fundamental passes this test, a ghost octave does not.
ODD_MIN_RATIO = 0.4

# Low notes seen through a weak microphone (comb search). A laptop microphone
# often hides everything below about 200 Hz, so a note like A0 (27.5 Hz) is
# only visible through its partials number 8 to 60. The normal search checks
# 10 partials and cannot see them. The comb search checks up to 40 partials,
# judges the note only over the stretch of partials that is actually
# visible, and fits the piano's stretch (B) for each candidate.
# A single-note answer scoring below this is refused. In 689 test recordings
# every right answer scored 0.30 or more and every wrong one 0.28 or less.
MIN_CONFIDENCE = 0.29
# Notes above this have few partials and score low even when right (very
# quiet C6 and above: 0.15 to 0.28), so the floor is lower above it.
MIN_CONFIDENCE_BELOW = 1000.0
# Above it a lower floor: the quietest right answers scored 0.15, a fan line
# taken for a note 0.11.
MIN_CONFIDENCE_HIGH = 0.13
COMB_MAX_F0 = 200.0           # only fundamentals below this are searched
COMB_MAX_HARMONICS = 64
COMB_MIN_MATCHES = 6          # fewer matched partials is not a comb
COMB_MIN_SPAN = 8             # matched partials must cover at least this range
COMB_MIN_RUN = 4              # seeds need this many matched partials in a row
COMB_SEED_PARTIALS = 20       # ... among the first partials only
COMB_SEED_MIN_MATCHES = 5
COMB_MIN_FILL = 0.5           # share of the visible stretch that is matched
COMB_TOLERANCE_FRACTION = 0.12   # match window = this fraction of f0, in Hz
COMB_B_VALUES = (2e-5, 5e-5, 1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3)
COMB_B_MAX = 2.5e-3           # no real piano string is stiffer than this
COMB_WIN_MARGIN = 1.15        # comb score must beat the normal one by 15%
COMB_GROWTH_STEPS = (16, 22, 30, 40, 52, 64)   # fit up to this partial, then grow
COMB_REFINE_TOP = 60          # this many best guesses get the fit refinement
COMB_REFINE_MAX_CENTS = 60.0
# A real low note explains most of the loudest peaks. A "series" assembled
# from stray peaks (ringing strings, noise) usually misses them.
COMB_STRONGEST_CHECKED = 4
COMB_STRONGEST_REQUIRED = 2

# Limits for the inharmonicity fit.
MAX_INHARMONICITY = 0.01
MAX_REFINE_SHIFT_CENTS = 100.0
FIT_OUTLIER_RELATIVE = 0.004


# A note peak that sits on a steady background line (a fan or hum tone) is
# only believed if it is clearly stronger than that line, and then only the
# excess counts. Lines are matched within this many cents.
BACKGROUND_MATCH_CENTS = 25.0
BACKGROUND_MIN_RATIO = 2.0


class Peak:
    def __init__(self, freq, amp):
        self.freq = freq
        self.amp = amp


class PitchResult:
    """One detected note.

    confidence / harmonic_score: 0 to 1, how well the harmonic series
    explains the spectrum (not a calibrated probability).
    strength: summed amplitude of the matched partials. Useful later to
    compare the loudness of notes or to estimate a velocity.
    """

    def __init__(self, freq, midi, name, cents, confidence, partials,
                 inharmonicity):
        self.freq = freq
        self.midi = midi
        self.name = name
        self.cents = cents
        self.confidence = confidence
        self.partials = partials          # list of (harmonic_number, Peak)
        self.inharmonicity = inharmonicity

        total = 0.0
        for h, peak in partials:
            total += peak.amp
        self.strength = total

    @property
    def harmonic_score(self):
        return self.confidence

    @property
    def in_piano_range(self):
        return notes.is_piano_note(self.midi)


def find_spectral_peaks(freqs, magnitude, floor_factor=None):
    """Local maxima of the spectrum with accurate frequencies.

    The frequency of each peak is refined by fitting a parabola through
    the peak bin and its two neighbours (on a log scale), which is far
    more accurate than the bin spacing.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    if freqs.ndim != 1 or magnitude.ndim != 1:
        raise ValueError("freqs and magnitude must be 1-D arrays")
    if len(freqs) != len(magnitude):
        raise ValueError("freqs and magnitude must have the same length")
    if len(freqs) < 4:
        return []
    if not (np.all(np.isfinite(freqs)) and np.all(np.isfinite(magnitude))):
        raise ValueError("spectrum contains NaN or infinite values")

    bin_width = freqs[1] - freqs[0]
    if bin_width <= 0:
        raise ValueError("frequencies must be increasing")
    first = max(1, int(MIN_FREQ / bin_width))
    last = int(PEAK_BAND_MAX / bin_width)
    if last > len(freqs) - 2:
        last = len(freqs) - 2
    band = magnitude[first:last]
    if len(band) < 3 or band.max() <= 0:
        return []

    # Two peaks closer than 2 "real" bins (the spacing before zero
    # padding) are just the main lobe of the window, not two partials.
    real_bin_width = bin_width * spectrum.STFT_PADDING_FACTOR
    min_distance = max(1, int(2 * real_bin_width / bin_width))

    window = int(2 * FLOOR_WINDOW_HZ / bin_width) | 1
    if window > len(band):
        window = len(band) | 1
    floor = ndimage.median_filter(band, size=window, mode="nearest")
    if floor_factor is None:
        floor_factor = PEAK_FLOOR_FACTOR
    height = np.maximum(MIN_PEAK_RELATIVE * band.max(), floor_factor * floor)
    indices, _ = signal.find_peaks(band, height=height, distance=min_distance)

    peaks = []
    for k in range(len(indices)):
        i = indices[k] + first
        a = math.log(magnitude[i - 1] + 1e-12)
        b = math.log(magnitude[i] + 1e-12)
        c = math.log(magnitude[i + 1] + 1e-12)
        denominator = a - 2.0 * b + c
        if denominator == 0:
            delta = 0.0
        else:
            delta = 0.5 * (a - c) / denominator
        freq = freqs[i] + delta * bin_width
        amp = math.exp(b - 0.25 * (a - c) * delta)
        peaks.append(Peak(freq, amp))
    return merge_close_peaks(peaks)


def merge_close_peaks(peaks, cents=MERGE_PEAKS_CENTS):
    """Combine peaks less than `cents` apart into one (see MERGE_PEAKS_CENTS).

    The merged peak has the summed amplitude and the amplitude-weighted
    frequency of the peaks it replaces.
    """
    if len(peaks) < 2:
        return peaks
    ordered = sorted(peaks, key=lambda p: p.freq)
    merged = []
    group = [ordered[0]]
    for i in range(1, len(ordered)):
        # measured from the FIRST peak of the group, so a dense row of noise
        # peaks cannot chain together into one huge peak
        gap = 1200.0 * math.log2(ordered[i].freq / group[0].freq)
        if gap < cents:
            group.append(ordered[i])
        else:
            merged.append(combine_peaks(group))
            group = [ordered[i]]
    merged.append(combine_peaks(group))
    return merged


def combine_peaks(group):
    if len(group) == 1:
        return group[0]
    total = 0.0
    weighted = 0.0
    for peak in group:
        total += peak.amp
        weighted += peak.amp * peak.freq
    return Peak(weighted / total, total)


def remove_background_peaks(peaks, background_peaks):
    """Take the steady background out of a list of note peaks.

    background_peaks are the peaks of the spectrum recorded before the note.
    A note peak on the same frequency is dropped unless it is at least
    BACKGROUND_MIN_RATIO times as strong as the background line there; a
    peak that stays loses the amplitude the background contributes.
    """
    if background_peaks is None or len(background_peaks) == 0:
        return peaks
    kept = []
    for peak in peaks:
        line = None
        for background in background_peaks:
            cents = abs(1200.0 * math.log2(peak.freq / background.freq))
            if cents <= BACKGROUND_MATCH_CENTS:
                if line is None or background.amp > line.amp:
                    line = background
        if line is None:
            kept.append(peak)
        elif peak.amp >= BACKGROUND_MIN_RATIO * line.amp:
            kept.append(Peak(peak.freq, peak.amp - line.amp))
    return kept


def match_harmonics(f0, peaks, b_max, tolerance_cents, highest_freq):
    """Find which peak (if any) sits at each harmonic of f0.

    Returns (matches, expected_count) where matches is a list of
    (harmonic_number, Peak).
    """
    matches = []
    expected_count = 0
    low_factor = 2.0 ** (-tolerance_cents / 1200.0)
    high_factor = 2.0 ** (tolerance_cents / 1200.0)

    for h in range(1, MAX_HARMONICS + 1):
        low = h * f0 * low_factor
        if low > highest_freq:
            break
        high = h * f0 * math.sqrt(1.0 + b_max * h * h) * high_factor
        expected_count += 1

        best = None
        for peak in peaks:
            if low <= peak.freq <= high:
                if best is None or peak.amp > best.amp:
                    best = peak
        if best is not None:
            matches.append((h, best))
    return matches, expected_count


def score_candidate(f0, peaks, total_amp, highest_freq, chord_mode=False):
    """0..1 harmonic score: how well the harmonics of f0 explain the spectrum."""
    matches, expected_count = match_harmonics(
        f0, peaks, MATCH_B_MAX, MATCH_TOLERANCE_CENTS, highest_freq)
    if expected_count == 0 or total_amp <= 0:
        return 0.0

    # A candidate that finds only one or two of its first ten partials is
    # not a note (room rumble does this). Very low notes with most of their
    # first partials hidden are handled by the comb search. The rule is only
    # for low candidates: a high note has one or two visible partials, and
    # other peaks (ringing strings) raise how many are "expected".
    if (not chord_mode and f0 < COMB_MAX_F0
            and len(matches) < min(MIN_MATCHED_PARTIALS, expected_count)):
        return 0.0

    # Share of the summed peak amplitudes that the candidate explains. This
    # is a sum of magnitudes, not of squared magnitudes, so it is not an
    # energy ratio.
    matched_amp = 0.0
    for h, peak in matches:
        matched_amp += peak.amp
    amplitude_explained = matched_amp / total_amp

    if chord_mode:
        # Chord mode: the low harmonics count the most (weight 1/h). In a
        # chord, a low "ghost" note can find a peak for most of its
        # harmonics among the other notes' partials, but it is missing its
        # own first partials, and a real note must have those.
        expected_weight = 0.0
        for h in range(1, expected_count + 1):
            expected_weight += 1.0 / h
        matched_weight = 0.0
        for h, peak in matches:
            matched_weight += 1.0 / h
        fill = matched_weight / expected_weight
    else:
        # Single note mode: every harmonic counts the same, which allows
        # a weak or missing fundamental on low notes.
        fill = len(matches) / expected_count
    score = amplitude_explained * fill

    strongest_matched = 0.0
    strongest_h = 0
    fundamental_amp = 0.0
    low_partials = 0
    for h, peak in matches:
        if peak.amp > strongest_matched:
            strongest_matched = peak.amp
            strongest_h = h
        if h == 1:
            fundamental_amp = peak.amp
        elif h <= 4:
            low_partials += 1

    # A missing fundamental is only believable if its next partials (2nd,
    # 3rd, 4th) are there. Matches only at the 5th to 10th partial are
    # almost always random noise peaks.
    if fundamental_amp == 0.0 and low_partials < 2:
        score = score * 0.3

    # Odd harmonics are the evidence that a candidate is a real note and
    # not just the octave below a higher one. If the strongest matched peak
    # is itself an odd harmonic of 3 or more (G#7 is the 5th harmonic of
    # E5) it is left out, because it would make a wrong candidate look
    # supported by the very peak it is trying to explain.
    even_amp = 0.0
    odd_amp = 0.0
    for h, peak in matches:
        if h == strongest_h and h >= 3 and h % 2 == 1:
            continue
        if h % 2 == 0:
            even_amp += peak.amp
        else:
            odd_amp += peak.amp
    # The odd harmonic test only decides above FUNDAMENTAL_REQUIRED_ABOVE_HZ.
    # Below that, notes often have weak odd partials (a dull tone, a small
    # speaker), and a missing fundamental is allowed anyway.
    odd_supported = True
    if (not chord_mode and f0 >= FUNDAMENTAL_REQUIRED_ABOVE_HZ
            and even_amp > 0 and odd_amp / even_amp < ODD_MIN_RATIO):
        odd_supported = False

    # A candidate far below the strongest peak (for example the octave
    # below it) can pick up credit from random noise peaks at its harmonic
    # positions. A real note this high up has a visible fundamental, so
    # penalise a missing or tiny one. In single note mode this is skipped
    # when the odd harmonics back the candidate (a genuine missing
    # fundamental); in chord mode it always applies.
    required_above = FUNDAMENTAL_REQUIRED_ABOVE_HZ
    if chord_mode:
        required_above = CHORD_FUNDAMENTAL_REQUIRED_ABOVE_HZ
    if (chord_mode or not odd_supported) and f0 >= required_above:
        if strongest_matched > 0:
            ratio = fundamental_amp / strongest_matched
            if ratio < FUNDAMENTAL_MIN_RATIO:
                factor = ratio / FUNDAMENTAL_MIN_RATIO
                if factor < 0.1:
                    factor = 0.1
                score = score * factor

    if not chord_mode and not odd_supported:
        factor = (odd_amp / even_amp) / ODD_MIN_RATIO
        if factor < 0.1:
            factor = 0.1
        score = score * factor
    return score


def fit_inharmonicity(usable):
    """Fit (f_h / h)^2 = f0^2 (1 + B h^2) to a list of (h, Peak).

    That is a straight line in h^2, so f0 and B come out of a line fit. One
    outlier (a noise peak that was matched by mistake) is dropped if it
    sits far from the line. Returns (f0, B) or None if the fit is not
    physically sensible.
    """
    points = list(usable)
    for attempt in range(2):
        xs = []
        ys = []
        for h, peak in points:
            xs.append(float(h * h))
            ys.append((peak.freq / h) ** 2)
        slope, intercept = np.polyfit(xs, ys, 1)

        worst_index = -1
        worst_error = 0.0
        for i in range(len(xs)):
            predicted = intercept + slope * xs[i]
            if predicted <= 0:
                return None
            error = abs(ys[i] - predicted) / predicted
            if error > worst_error:
                worst_error = error
                worst_index = i

        if worst_error > FIT_OUTLIER_RELATIVE and len(points) > 3 \
                and attempt == 0:
            del points[worst_index]
            continue
        break

    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    if intercept <= 0:
        return None
    b = slope / intercept
    if b < 0.0 or b > MAX_INHARMONICITY:
        return None
    return math.sqrt(intercept), b


def refine_f0(f0_guess, peaks, highest_freq):
    """Improve the fundamental estimate using the matched partials.

    With three or more partials the inharmonicity fit above is used. This
    also works when the fundamental itself is missing from the recording.
    If the result is not finite, not positive or moves further from the
    guess than string stiffness can explain, the guess is kept.
    """
    f0 = f0_guess
    b = 0.0
    for _ in range(3):
        matches, expected = match_harmonics(f0, peaks, b + 2e-4,
                                            25.0, highest_freq)
        # only use the lower partials, they are the most reliable
        usable = []
        for h, peak in matches:
            if h <= 8:
                usable.append((h, peak))
        if len(usable) == 0:
            break

        if len(usable) >= 3:
            fitted = fit_inharmonicity(usable)
            if fitted is not None:
                f0, b = fitted
                continue

        h, peak = usable[0]
        f0 = peak.freq / h
        b = 0.0

    if not math.isfinite(f0) or f0 <= 0:
        return f0_guess, 0.0
    shift = abs(1200.0 * math.log2(f0 / f0_guess))
    if shift > MAX_REFINE_SHIFT_CENTS:
        return f0_guess, 0.0
    return f0, b


def comb_matches(f0, b, peaks, highest_freq, max_h=COMB_MAX_HARMONICS):
    """Match the partials of f0 (with stretch b) to peaks, up to 40 partials.

    The match window is a fraction of f0 in Hz instead of a number of cents:
    at partial 40 a window of 40 cents would be wider than the spacing
    between partials for a low note, and every peak would match.
    Returns a list of (harmonic_number, Peak).
    """
    tolerance = COMB_TOLERANCE_FRACTION * f0
    matches = []
    for h in range(1, max_h + 1):
        target = f0 * h * math.sqrt(1.0 + b * h * h)
        if target > highest_freq + tolerance:
            break
        best = None
        for peak in peaks:
            if abs(peak.freq - target) <= tolerance:
                if best is None or peak.amp > best.amp:
                    best = peak
        if best is not None:
            matches.append((h, best))
    return matches


def score_comb(f0, b, peaks, total_amp, highest_freq):
    """Score of a comb candidate, or (0.0, []) if it is not convincing."""
    matches = comb_matches(f0, b, peaks, highest_freq)
    if len(matches) < COMB_MIN_MATCHES or total_amp <= 0:
        return 0.0, matches

    # The fundamental and the first partials may be invisible, so the
    # candidate is only judged between its first and last matched partial.
    first_h = matches[0][0]
    last_h = matches[len(matches) - 1][0]
    # Room rumble (a few low tones) can mimic the first partials of a very
    # low note; a real note keeps matching over a wide range of partials.
    if last_h - first_h < COMB_MIN_SPAN:
        return 0.0, matches
    fill = len(matches) / float(last_h - first_h + 1)
    if fill < COMB_MIN_FILL:
        return 0.0, matches

    matched_amp = 0.0
    even_amp = 0.0
    odd_amp = 0.0
    for h, peak in matches:
        matched_amp += peak.amp
        if h % 2 == 0:
            even_amp += peak.amp
        else:
            odd_amp += peak.amp
    score = (matched_amp / total_amp) * fill

    # Does the candidate explain the loudest peaks?
    ranked = sorted(peaks, key=lambda p: p.amp, reverse=True)
    checked = ranked[:COMB_STRONGEST_CHECKED]
    required = COMB_STRONGEST_REQUIRED
    if required > len(checked):
        required = len(checked)
    explained = 0
    for peak in checked:
        for h, matched in matches:
            if matched is peak:
                explained += 1
                break
    if explained < required:
        return 0.0, matches

    # A candidate an octave below the real note only matches its even
    # partials, the odd ones are missing.
    if even_amp > 0 and odd_amp / even_amp < ODD_MIN_RATIO:
        factor = (odd_amp / even_amp) / ODD_MIN_RATIO
        if factor < 0.1:
            factor = 0.1
        score = score * factor
    return score, matches


def comb_candidates(peaks):
    """(f0, b) guesses: each strong peak may be partial d of a low note."""
    ranked = sorted(peaks, key=lambda p: p.amp, reverse=True)
    seen = {}
    for peak in ranked[:STRONGEST_PEAKS_TO_TRY]:
        for b in COMB_B_VALUES:
            for d in range(1, COMB_MAX_HARMONICS + 1):
                f0 = peak.freq / (d * math.sqrt(1.0 + b * d * d))
                if f0 < MIN_FREQ or f0 > COMB_MAX_F0:
                    continue
                key = (int(round(f0 * 4)), b)
                seen[key] = (f0, b)
    return list(seen.values())


def longest_run(matches):
    """Longest stretch of consecutive harmonic numbers in a match list.

    Chance matches rarely line up in a row. A real series does: the
    partials of A0 from number 10 to 16 are all there.
    """
    best = 0
    run = 0
    previous = -10
    for h, peak in matches:
        if h == previous + 1:
            run += 1
        else:
            run = 1
        previous = h
        if run > best:
            best = run
    return best


def refine_comb(f0, b, peaks, total_amp, highest_freq):
    """Trace the series outward, refitting f0 and B as it grows.

    The spacing of a real string's partials widens with the partial number,
    so a stretch that is slightly off makes the high partials miss their
    windows, and a few accidental matches up there pull a fit that uses all
    of them away from the truth. So the fit starts with the first partials
    only, predicts the next ones, refits, and so on up to the last partial.
    The strict rules (score_comb) are applied to the final result only.
    Returns (f0, b, score, matches).
    """
    for limit in COMB_GROWTH_STEPS:
        for _ in range(2):
            matches = comb_matches(f0, b, peaks, highest_freq, limit)
            if len(matches) < 4:
                break
            fitted = fit_inharmonicity(matches)
            if fitted is None:
                break
            new_f0, new_b = fitted
            if new_b > COMB_B_MAX:
                break
            if abs(1200.0 * math.log2(new_f0 / f0)) > COMB_REFINE_MAX_CENTS:
                break
            f0, b = new_f0, new_b
    score, matches = score_comb(f0, b, peaks, total_amp, highest_freq)
    return f0, b, score, matches


def search_low_comb(peaks, total_amp, highest_freq):
    """Best comb candidate as (f0, b, score, matches), or None."""
    # Stage 1: seed with the candidates that match the most partials. The
    # strict score is not used here, a candidate with a slightly wrong
    # stretch looks bad until it has been refined.
    seeds = []
    for f0, b in comb_candidates(peaks):
        # Seeds are judged on the first partials only: there the stretch
        # barely matters, so a seed with a slightly wrong B still shows its
        # run. At partial 60 the same error moves the partial by 100 Hz.
        found = comb_matches(f0, b, peaks, highest_freq, COMB_SEED_PARTIALS)
        run = longest_run(found)
        if run >= COMB_MIN_RUN and len(found) >= COMB_SEED_MIN_MATCHES:
            seeds.append(((run, len(found)), f0, b))
    if len(seeds) == 0:
        return None
    seeds.sort(reverse=True)

    # Seeds within 1% of a better seed would refine to the same answer.
    distinct = []
    for count, f0, b in seeds:
        new = True
        for other in distinct:
            if abs(f0 / other[1] - 1.0) < 0.01:
                new = False
                break
        if new:
            distinct.append((count, f0, b))

    # Lowest pitch first. A seed at a multiple of the true pitch has a longer
    # run of matches (every 6th partial of A0 is a partial of the 174 Hz
    # comb), but a seed BELOW the true pitch only matches every second or
    # third partial and has no long run. So the lowest seed with a real run
    # is the one to refine first.
    distinct.sort(key=lambda seed: seed[1])

    results = []
    for i in range(min(COMB_REFINE_TOP, len(distinct))):
        count, f0, b = distinct[i]
        result = refine_comb(f0, b, peaks, total_amp, highest_freq)
        if result[2] > 0.0:
            results.append(result)
    if len(results) == 0:
        return None

    top = 0.0
    for r in results:
        if r[2] > top:
            top = r[2]
    # equal scores: the lowest wins, as in search_fundamental
    best = None
    for r in results:
        if r[2] >= top * 0.99 and (best is None or r[0] < best[0]):
            best = r
    return best


def peak_totals(peaks):
    """Sum of all peak amplitudes and the frequency of the highest peak."""
    total_amp = 0.0
    highest_freq = 0.0
    for peak in peaks:
        total_amp += peak.amp
        if peak.freq > highest_freq:
            highest_freq = peak.freq
    return total_amp, highest_freq


def search_fundamental(peaks, total_amp, highest_freq, debug=False,
                       tie_margin=0.01, chord_mode=False):
    """Try candidate fundamentals. Returns (f0, score), or (None, 0.0).

    Candidates come from the strongest peaks: each one might be the
    fundamental, or the 2nd, 3rd ... partial of a lower fundamental.
    tie_margin: candidates scoring within this FRACTION of the best score
    (0.01 = within 1%) are treated as tied, and the lowest of them wins. It
    is relative because quiet recordings give small scores everywhere, and a
    fixed margin of 0.02 then made a ghost note at a third of the true
    score "tied" with the real note.
    chord_mode: stricter scoring that is needed when several notes sound
    at once (see score_candidate).
    """
    ranked = sorted(peaks, key=lambda p: p.amp, reverse=True)
    strongest = ranked[:STRONGEST_PEAKS_TO_TRY]

    candidates = []
    for peak in strongest:
        for divisor in range(1, MAX_DIVISOR + 1):
            candidate = peak.freq / divisor
            if candidate < MIN_FREQ or candidate > MAX_FREQ:
                continue
            score = score_candidate(candidate, peaks, total_amp,
                                    highest_freq, chord_mode)
            if debug:
                print("  candidate %8.2f Hz  score %.3f" % (candidate, score))
            candidates.append((candidate, score))

    if len(candidates) == 0:
        return None, 0.0

    top_score = 0.0
    for candidate, score in candidates:
        if score > top_score:
            top_score = score
    if top_score <= 0.0:
        return None, 0.0

    # Every candidate that scores nearly as well as the best one is a
    # contender. Among those, prefer the lowest: missing a fundamental
    # (and reporting its 2nd partial) is a more common mistake than
    # inventing one. The scoring above already removes the ghost octaves,
    # so only candidates with real support are in this tie. The comparison
    # is always against the TOP score, so the choice cannot slowly drift
    # down to a poor candidate.
    best_f0 = None
    best_score = 0.0
    for candidate, score in candidates:
        if score < top_score * (1.0 - tie_margin):
            continue
        if best_f0 is None or candidate < best_f0:
            best_f0 = candidate
            best_score = score
    return best_f0, best_score


def build_result(f0_guess, score, peaks, highest_freq, a4=notes.DEFAULT_A4):
    """Refine a fundamental guess and wrap it in a PitchResult."""
    f0, b = refine_f0(f0_guess, peaks, highest_freq)
    midi, name, cents = notes.describe_frequency(f0, a4)
    partials, expected = match_harmonics(f0, peaks, b + 2e-4, 25.0,
                                         highest_freq)
    return PitchResult(f0, midi, name, cents, score, partials, b)


def refuse_if_unsure(result, min_confidence):
    """The result, or None if it is a low scoring note in the range where
    low scores have only been seen on wrong answers."""
    if result is None:
        return None
    floor = min_confidence
    if result.freq >= MIN_CONFIDENCE_BELOW:
        floor = min(min_confidence, MIN_CONFIDENCE_HIGH)
    if result.confidence < floor:
        return None
    return result


def detect_note(freqs, magnitude, a4=notes.DEFAULT_A4, debug=False,
                background_peaks=None, min_confidence=0.0):
    """Find the single note in a spectrum. Returns a PitchResult or None.

    Assumes the spectrum holds ONE note. For several notes at once use
    detect_pitches. background_peaks (optional) are the peaks of the
    sound before the note, see remove_background_peaks.
    """
    peaks = find_spectral_peaks(freqs, magnitude)
    peaks = remove_background_peaks(peaks, background_peaks)
    if len(peaks) == 0:
        return None

    total_amp, highest_freq = peak_totals(peaks)
    best_f0, best_score = search_fundamental(peaks, total_amp, highest_freq,
                                             debug)

    # A low note seen only through its high partials: the comb search wins
    # if its series explains the spectrum better than the normal search.
    comb_peaks = find_spectral_peaks(freqs, magnitude, COMB_PEAK_FLOOR_FACTOR)
    comb_peaks = remove_background_peaks(comb_peaks, background_peaks)
    comb_total, comb_highest = peak_totals(comb_peaks)
    comb = None
    if len(comb_peaks) > 0:
        comb = search_low_comb(comb_peaks, comb_total, comb_highest)
    if debug and comb is not None:
        print("  comb      %8.2f Hz  score %.3f  (%d partials)"
              % (comb[0], comb[2], len(comb[3])))
    if comb is not None and (best_f0 is None
                          or comb[2] > best_score * COMB_WIN_MARGIN):
        f0, b, score, matches = comb
        midi, name, cents = notes.describe_frequency(f0, a4)
        result = PitchResult(f0, midi, name, cents, score, matches, b)
        return refuse_if_unsure(result, min_confidence)

    if best_f0 is None:
        return None
    result = build_result(best_f0, best_score, peaks, highest_freq, a4)
    return refuse_if_unsure(result, min_confidence)


def detect_pitches(freqs, magnitude, a4=notes.DEFAULT_A4, max_notes=1,
                   debug=False):
    """Find up to max_notes notes in one spectrum, lowest note first.

    This is the single entry point for the rest of the program: with
    max_notes=1 it is the single note detector, with more it uses the
    chord detector (chords.py). Always returns a list.
    """
    if max_notes < 1:
        raise ValueError("max_notes must be at least 1")
    if max_notes == 1:
        result = detect_note(freqs, magnitude, a4, debug)
        if result is None:
            return []
        return [result]

    import chords      # imported here because chords.py imports this module
    return chords.detect_chord(freqs, magnitude, a4, max_notes=max_notes,
                               debug=debug)