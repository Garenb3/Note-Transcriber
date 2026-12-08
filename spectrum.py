"""Loudness, onsets and spectra of a recording.

Layers, from the whole recording down to one note:

  compute_spectrogram   STFT of the whole recording (time-frequency plot)
  find_onsets           where notes start
  find_note_segment     the steady part of one note
  segment_spectrum      average spectrum of any slice of the recording
  note_spectrum         find_note_segment + segment_spectrum in one call

Everything works on mono audio as a 1-D array plus its sample rate. Times
are always in samples or seconds, never assumed to be 44.1 kHz.
"""

import math

import numpy as np
from scipy import ndimage, signal

# Skip the first moments of a note: the hammer hit is noisy and not pitched.
# Trade-off: a longer skip avoids more of the noisy attack, a shorter one
# keeps more of a short note. With 40 ms every note of 150 ms or longer is
# transcribed; 20 ms also accepts notes of 100 ms but cost two four-note
# chords in the chord tests. Real piano attacks are noisier than the
# synthetic ones, so raise it (0.06) if the attack still disturbs the result.
ATTACK_SKIP_SECONDS = 0.04
# How much of the note we analyse after the attack.
MAX_ANALYSIS_SECONDS = 0.8
# Low notes get a longer look (their partials are closer together).
LOW_NOTE_ANALYSIS_SECONDS = 1.5
# Shorter than this and low notes cannot be told apart reliably, so we
# return "no note" instead of a guess.
MIN_ANALYSIS_SECONDS = 0.08
# Number of 10 ms loudness frames in the median filter that ignores very
# short loud events (a key thump). It has to be more than twice as long as
# the thump: 11 survived a thump 6 times louder than the note, 7 did not.
MEDIAN_FRAMES = 11
# Below this loudness (RMS) we say nothing was played. Very low on purpose:
# a soft note picked up by a laptop microphone can be quieter than 0.003.
SILENCE_RMS = 0.0003

# Window length in seconds (rounded to a power of two samples). This sets the
# real frequency resolution: about 1 / 0.37 s = 2.7 Hz between bins. The
# window is defined in seconds so that 48 kHz or 96 kHz recordings get the
# same resolution as 44.1 kHz ones.
STFT_WINDOW_SECONDS = 0.37
# Twice as long, for the second look at very low chords.
LOW_CHORD_WINDOW_SECONDS = 0.74
# Zero padding only makes the plotted peaks smoother and easier to locate.
# It does NOT add resolution: only a longer recording does that.
STFT_PADDING_FACTOR = 4

# Onset detection with spectral flux: how much NEW energy appears in the
# spectrum from one short frame to the next. A struck piano key adds energy
# at many frequencies at once. An onset is a flux peak that stands this many
# median absolute deviations above the local median of the flux; 14 found
# every onset and no false ones in the synthetic tests (6 gave false ones).
ONSET_WINDOW_SECONDS = 0.046
ONSET_HOP_SECONDS = 0.0116
ONSET_THRESHOLD = 14.0
ONSET_MIN_GAP_SECONDS = 0.08
# A recording that is already loud at its first frame counts as a note
# starting at time 0 only if that start is clearly louder than the typical
# loudness of the recording. A steady fan is about 1.35 times; a note that
# starts at once and dies away was at least 1.56 in the synthetic tests.
START_MIN_RATIO = 1.5
# Second evidence of a key press, for notes whose attack has almost no
# broadband energy (a very low, dull tone): the loudest moment is at least
# this many times the quiet level of the recording. Measured: real laptop
# fan recordings 2.0, simulated fans 1.1 to 1.6, any note after a moment of
# silence far above 3.
LOUDNESS_RISE_MIN = 3.0
RISE_MIN_LEVEL = 5.0 * SILENCE_RMS


def validate_audio(audio, sample_rate):
    """Check the input and return the audio as a float64 1-D array."""
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError):
        raise ValueError("sample rate must be a number, got %r" % sample_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("sample rate must be positive, got %r" % sample_rate)

    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("audio must be a 1-D mono array, got shape %r"
                         % (audio.shape,))
    if len(audio) > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("audio contains NaN or infinite values")
    return audio


def frame_rms(audio, sample_rate, frame_seconds=0.02, hop_seconds=0.01):
    """Loudness of the signal over time. Returns (rms_values, hop_in_samples).

    Trailing samples that do not fill a whole frame are ignored. A recording
    shorter than one frame gives an empty result.
    """
    audio = validate_audio(audio, sample_rate)
    frame = max(1, int(round(frame_seconds * sample_rate)))
    hop = max(1, int(round(hop_seconds * sample_rate)))
    if len(audio) < frame:
        return np.zeros(0), hop

    # running sum of squares, so every frame costs two lookups
    cumulative = np.concatenate(([0.0], np.cumsum(audio * audio)))
    starts = np.arange(0, len(audio) - frame + 1, hop)
    sums = cumulative[starts + frame] - cumulative[starts]
    rms = np.sqrt(np.maximum(sums / frame, 0.0))
    return rms, hop


def smooth_loudness(rms, size=MEDIAN_FRAMES):
    """Median filter over the loudness values.

    It removes very short loud events (a key thump, a click, a knock on
    the piano) so they are not mistaken for a note. mode="nearest" repeats
    the edge values instead of padding with zeros, so very short
    recordings are not distorted.
    """
    if len(rms) == 0:
        return rms
    size = max(1, min(size, len(rms)))
    return ndimage.median_filter(rms, size=size, mode="nearest")


def find_note_segment(audio, sample_rate, first_sample=0, last_sample=None,
                      max_seconds=None):
    """Return (start, end) sample indices of the steady part of one note.

    Only the region first_sample to last_sample is searched, so a caller
    that has found several onsets can analyse one note at a time. The
    window is fixed in length (up to MAX_ANALYSIS_SECONDS after the
    attack) and is not cut short when the note decays: a microphone
    cannot tell a decaying note from a released key.

    Returns None if the region is silent or the note is too short.
    """
    audio = validate_audio(audio, sample_rate)
    if last_sample is None or last_sample > len(audio):
        last_sample = len(audio)
    if first_sample < 0:
        first_sample = 0
    if last_sample - first_sample < 2:
        return None
    region = audio[first_sample:last_sample]

    rms, hop = frame_rms(region, sample_rate)
    if len(rms) == 0:
        return None
    smooth = smooth_loudness(rms)
    peak = smooth.max()
    if peak < SILENCE_RMS:
        return None

    # first frame that is clearly louder than the background
    threshold = 0.15 * peak
    onset_frame = 0
    for i in range(len(smooth)):
        if smooth[i] >= threshold:
            onset_frame = i
            break

    start = onset_frame * hop + int(ATTACK_SKIP_SECONDS * sample_rate)
    if max_seconds is None:
        max_seconds = MAX_ANALYSIS_SECONDS
    end = start + int(max_seconds * sample_rate)
    if end > len(region):
        end = len(region)

    if end - start < int(MIN_ANALYSIS_SECONDS * sample_rate):
        return None
    return start + first_sample, end + first_sample


def find_onsets(audio, sample_rate, threshold=ONSET_THRESHOLD,
                min_gap_seconds=ONSET_MIN_GAP_SECONDS):
    """Sample positions where a new note (or chord) starts.

    Uses spectral flux (see ONSET_THRESHOLD). It finds the start of a key
    press even when an earlier note is still ringing, and it does not
    depend on how loud the recording is. Returns a list of sample
    positions, accurate to roughly one frame (about 25 ms).
    """
    audio = validate_audio(audio, sample_rate)
    rms, rms_hop = frame_rms(audio, sample_rate)
    if len(rms) == 0 or rms.max() < SILENCE_RMS:
        return []

    window = int(2 ** round(math.log2(ONSET_WINDOW_SECONDS * sample_rate)))
    hop = max(1, int(round(ONSET_HOP_SECONDS * sample_rate)))
    if len(audio) < window + 2 * hop:
        return []

    freqs, times, z = signal.stft(audio, fs=sample_rate, window="hann",
                                  nperseg=window, noverlap=window - hop,
                                  boundary=None, padded=False)
    logmag = np.log1p(100.0 * np.abs(z))
    rise = np.diff(logmag, axis=1)
    rise[rise < 0.0] = 0.0
    flux = np.concatenate(([0.0], rise.sum(axis=0)))

    size = max(3, int(0.4 / ONSET_HOP_SECONDS)) | 1
    baseline = ndimage.median_filter(flux, size=size, mode="nearest")
    mad = float(np.median(np.abs(flux - np.median(flux))))
    if mad < 1e-3:
        mad = 1e-3
    min_gap_frames = max(1, int(round(min_gap_seconds * sample_rate / hop)))
    peaks, _ = signal.find_peaks(flux, height=baseline + threshold * mad,
                                 distance=min_gap_frames)

    onsets = []
    for p in peaks:
        onsets.append(int(times[p] * sample_rate))

    # A recording that starts with a note has no earlier frame to compare
    # with, so the flux cannot see that onset. If it is loud from the very
    # first frame, call position 0 an onset.
    start_level = float(np.mean(rms[:5]))
    typical = float(np.median(rms))
    if rms[0] > 0.15 * rms.max() and start_level >= START_MIN_RATIO * typical:
        if len(onsets) == 0 or onsets[0] > min_gap_seconds * sample_rate:
            onsets.insert(0, 0)
    return onsets


def starts_on_attack(audio, sample_rate):
    """True if the recording begins right at a key press (a file cut at the
    attack, or a recording started a moment too late).

    There is no quiet part before it, so no onset can be seen. The sound
    is recognised by its shape: it peaks within the first 0.4 s, is still
    at least half as loud 0.5 s later (so it is not a click or a start-up
    glitch of the microphone) and has faded to 60% or less after 1.5 s (so
    it is not a steady fan).
    """
    rms, hop = frame_rms(audio, sample_rate)
    frames_per_second = sample_rate / float(hop)
    if len(rms) < int(1.8 * frames_per_second):
        return False
    smooth = smooth_loudness(rms)
    early = int(0.4 * frames_per_second)
    peak = float(smooth[:early + 1].max())
    if peak < RISE_MIN_LEVEL:
        return False
    still = float(smooth[int(0.5 * frames_per_second):int(0.7 * frames_per_second)].mean())
    later = float(smooth[int(1.5 * frames_per_second):int(1.8 * frames_per_second)].mean())
    return still >= 0.5 * peak and later <= 0.6 * peak


def loudness_rise(audio, sample_rate):
    """Steepest climb in loudness within 0.3 s: the loudness after the
    climb divided by the loudness before it.

    A steady sound (a fan) gives 1 to 2. A key press from a quiet moment
    gives much more. The first 0.1 s are skipped because microphones
    often glitch when they start, and a climb only counts if it ends above
    RISE_MIN_LEVEL, so the rise of a faint noise floor does not.
    """
    rms, hop = frame_rms(audio, sample_rate)
    if len(rms) == 0:
        return 0.0
    smooth = smooth_loudness(rms)
    frames_per_second = sample_rate / float(hop)
    first = int(0.1 * frames_per_second)
    span = int(0.3 * frames_per_second)
    floor = 0.3 * SILENCE_RMS

    best = 0.0
    for i in range(first, len(smooth)):
        before = smooth[i]
        if before < floor:
            before = floor
        last = min(len(smooth), i + span + 1)
        for j in range(i + 1, last):
            if smooth[j] < RISE_MIN_LEVEL:
                continue
            ratio = smooth[j] / before
            if ratio > best:
                best = ratio
    return best


# Background estimate: the quiet moment before the key press. Skip the very
# start (microphones glitch when they start) and stop a little before the
# detected onset (the onset time can be late by about one frame).
BACKGROUND_SKIP_SECONDS = 0.02
BACKGROUND_GUARD_SECONDS = 0.06
# Less quiet than this before the key press and no background is measured.
BACKGROUND_MIN_SECONDS = 0.15


def background_segment(audio, sample_rate, onset):
    """(start, end) of the audio before the onset that can serve as the
    background, or None if there is too little of it."""
    start = int(BACKGROUND_SKIP_SECONDS * sample_rate)
    end = onset - int(BACKGROUND_GUARD_SECONDS * sample_rate)
    if end - start < int(BACKGROUND_MIN_SECONDS * sample_rate):
        return None
    return start, end


def background_spectrum(audio, sample_rate, onset):
    """Average spectrum of the sound before the onset: (freqs, magnitude),
    or None when the recording does not start with enough quiet.

    The background is usually shorter than the note's analysis window, so
    it is analysed with the largest power-of-two window that fits (a coarser
    frequency resolution). A steady tone's peak height is proportional to
    the window length, so the magnitudes are scaled to what the full-length
    window would give, and they can be compared with the note's spectrum.
    """
    segment = background_segment(audio, sample_rate, onset)
    if segment is None:
        return None
    audio = validate_audio(audio, sample_rate)
    piece = audio[segment[0]:segment[1]]
    piece = piece - np.mean(piece)

    full = default_window_size(sample_rate)
    window = full
    while window > len(piece):
        window = window // 2
    if window < 256:
        return None
    freqs, times, magnitude = compute_stft(piece, sample_rate,
                                           window_size=window)
    return freqs, magnitude.mean(axis=1) * (full / float(window))


def default_window_size(sample_rate, seconds=STFT_WINDOW_SECONDS):
    """STFT window length in samples for this sample rate."""
    return int(2 ** round(math.log2(seconds * sample_rate)))


def compute_stft(audio, sample_rate, window_size=None, overlap=0.75):
    """Short-time Fourier transform.

    Returns (freqs, times, magnitude) where magnitude has one row per
    frequency and one column per time frame. This is the array the GUI
    will later draw as a time-frequency plot.
    """
    audio = validate_audio(audio, sample_rate)
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be at least 0 and below 1")
    if len(audio) < 2:
        raise ValueError("need at least 2 samples for an STFT")
    if window_size is None:
        window_size = default_window_size(sample_rate)
    if window_size < 2:
        raise ValueError("window size must be at least 2 samples")
    if len(audio) < window_size:
        window_size = len(audio)
    noverlap = int(window_size * overlap)
    nfft = window_size * STFT_PADDING_FACTOR

    freqs, times, z = signal.stft(audio, fs=sample_rate, window="hann",
                                  nperseg=window_size, noverlap=noverlap,
                                  nfft=nfft, boundary=None, padded=False)
    return freqs, times, np.abs(z)


def compute_spectrogram(audio, sample_rate, hop_seconds=0.05,
                        window_size=None):
    """STFT of a whole recording, with a chosen time step between columns.

    Returns (freqs, times, magnitude). Use this for the time-frequency plot
    and for frame-by-frame analysis of a long recording.
    """
    audio = validate_audio(audio, sample_rate)
    if hop_seconds <= 0:
        raise ValueError("hop must be positive")
    if window_size is None:
        window_size = default_window_size(sample_rate)
    hop = max(1, int(round(hop_seconds * sample_rate)))
    overlap = 1.0 - hop / float(window_size)
    if overlap < 0.0:
        overlap = 0.0
    if overlap > 0.99:
        overlap = 0.99
    return compute_stft(audio, sample_rate, window_size, overlap)


def segment_spectrum(audio, sample_rate, start, end, window_seconds=None):
    """Average spectrum of audio[start:end]. Returns (freqs, magnitude).

    Averaging over time is right for one sustained note or one chord. A
    slice that contains two different notes would blur them together, so
    cut the recording at the onsets first.
    """
    audio = validate_audio(audio, sample_rate)
    piece = audio[start:end]
    if len(piece) < 2:
        return None
    piece = piece - np.mean(piece)      # remove any DC offset from the mic
    window_size = None
    if window_seconds is not None:
        window_size = default_window_size(sample_rate, window_seconds)
    freqs, times, magnitude = compute_stft(piece, sample_rate, window_size)
    return freqs, magnitude.mean(axis=1)


def note_spectrum(audio, sample_rate, first_sample=0, last_sample=None,
                  max_seconds=None, window_seconds=None):
    """Average spectrum of the steady part of one note (or one chord).

    Returns (freqs, magnitude) or None if no note was found.
    """
    segment = find_note_segment(audio, sample_rate, first_sample, last_sample,
                                max_seconds)
    if segment is None:
        return None
    start, end = segment
    return segment_spectrum(audio, sample_rate, start, end, window_seconds)