"""Robustness tests: octave choice, every key at several sample rates, short
notes, things that are not notes, bad input, onsets, and notes.py.

Run with:   python tests/test_robustness.py     (prints a report)
        or: pytest tests/test_robustness.py
"""

import math
import os
import sys

import numpy as np
import main
import notes
import pitch
import spectrum
from synth import synth_piano_note

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def tone(f0, amps, sample_rate=44100, duration=1.5, tau=1.2, noise=0.003,
         lead=0.2, b=3e-4, seed=0):
    """A note built from chosen partials: amps maps harmonic number to level.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sample_rate)) / sample_rate
    x = np.zeros(len(t))
    for h in amps:
        freq = f0 * h * math.sqrt(1 + b * h * h)
        if freq > 0.45 * sample_rate:
            continue
        decay = tau / (1 + 0.3 * (h - 1))
        x += (amps[h] * np.exp(-t / decay)
              * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28)))
    x = 0.4 * x / np.max(np.abs(x))
    x = np.concatenate([np.zeros(int(lead * sample_rate)), x])
    x = x + rng.normal(0, noise, len(x))
    return x.astype(np.float32), sample_rate


def harmonic_shapes():
    shapes = {}
    shapes["pure sine"] = {1: 1.0}

    strong = {}
    for h in range(1, 10):
        strong[h] = 1.0 / h ** 0.7
    shapes["strong harmonics"] = strong

    weak = {}
    for h in range(1, 10):
        weak[h] = 1.0 / h
    weak[1] = 0.1
    shapes["weak fundamental"] = weak

    missing = {}
    for h in range(2, 10):
        missing[h] = 1.0 / h
    shapes["missing fundamental"] = missing
    return shapes


# ---------------------------------------------------------------------------
# octave choice
# ---------------------------------------------------------------------------

OCTAVE_NOTES = [(880.0, "A5"), (440.0, "A4"), (220.0, "A3"), (110.0, "A2"),
                (55.0, "A1")]


def octave_failures():
    failures = []
    for f0, expected in OCTAVE_NOTES:
        for shape_name, amps in harmonic_shapes().items():
            for seed in range(3):
                for noise in (0.003, 0.02):
                    audio, sr = tone(f0, amps, noise=noise, seed=seed)
                    result = main.transcribe(audio, sr)
                    if result is None or result.name != expected:
                        got = "nothing"
                        if result is not None:
                            got = result.name
                        failures.append((expected, shape_name, got))
    return failures


def test_octave_choice():
    assert octave_failures() == []


# ---------------------------------------------------------------------------
# every key, several sample rates
# ---------------------------------------------------------------------------

def sample_rate_failures(rates=(22050, 44100, 48000, 96000)):
    failures = []
    for rate in rates:
        for midi in range(notes.PIANO_LOWEST_MIDI,
                          notes.PIANO_HIGHEST_MIDI + 1):
            audio, sr = synth_piano_note(midi, sample_rate=rate, seed=midi,
                                         noise_db=-45.0)
            result = main.transcribe(audio, sr)
            if result is None or result.midi != midi:
                got = "nothing"
                if result is not None:
                    got = result.name
                failures.append((rate, notes.midi_to_name(midi), got))
    return failures


def test_all_keys_all_sample_rates():
    assert sample_rate_failures() == []


# ---------------------------------------------------------------------------
# short notes: must work from 150 ms, and never return a wrong note
# ---------------------------------------------------------------------------

def short_note_results(duration):
    ok = 0
    wrong = []
    nothing = 0
    for midi in range(21, 109, 6):
        audio, sr = synth_piano_note(midi, duration=duration, seed=midi,
                                     noise_db=-45.0, lead_silence=0.2)
        result = main.transcribe(audio, sr)
        if result is None:
            nothing += 1
        elif result.midi == midi:
            ok += 1
        else:
            wrong.append((notes.midi_to_name(midi), result.name))
    return ok, wrong, nothing


def test_short_notes():
    for duration in (0.15, 0.20, 0.30, 0.50):
        ok, wrong, nothing = short_note_results(duration)
        assert wrong == [] and nothing == 0, (duration, wrong, nothing)
    # too short to judge: "no note" is fine, a wrong note is not
    for duration in (0.06, 0.08, 0.10):
        ok, wrong, nothing = short_note_results(duration)
        assert wrong == [], (duration, wrong)


# ---------------------------------------------------------------------------
# things that are not notes
# ---------------------------------------------------------------------------

def non_note_scores():
    rng = np.random.default_rng(5)
    sr = 44100
    scores = {}

    scores["silence"] = np.zeros(sr * 2, dtype=np.float32)
    scores["white noise 0.001"] = 0.001 * rng.normal(size=sr * 2)
    scores["white noise 0.05"] = 0.05 * rng.normal(size=sr * 2)
    click = np.zeros(sr * 2)
    click[sr] = 0.8
    scores["one click"] = click + rng.normal(0, 0.002, sr * 2)
    click2 = np.zeros(sr * 2)
    click2[sr] = 0.8
    click2[int(1.3 * sr)] = 0.6
    scores["two clicks"] = click2 + rng.normal(0, 0.002, sr * 2)

    out = {}
    for label in scores:
        result = main.transcribe(scores[label].astype(np.float32), sr)
        if result is None:
            out[label] = None
        else:
            out[label] = result.harmonic_score
    return out


def test_non_notes_score_low():
    for label, score in non_note_scores().items():
        assert score is None or score < 0.15, (label, score)


def test_real_notes_score_higher_than_non_notes():
    lowest = 1.0
    for midi in range(21, 109, 3):
        audio, sr = synth_piano_note(midi, seed=midi, noise_db=-35.0)
        result = main.transcribe(audio, sr)
        assert result is not None and result.midi == midi
        if result.harmonic_score < lowest:
            lowest = result.harmonic_score
    assert lowest > 0.3, lowest


# ---------------------------------------------------------------------------
# bad input
# ---------------------------------------------------------------------------

def expect_value_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    return False


def test_bad_input():
    good = np.zeros(44100, dtype=np.float32)
    assert expect_value_error(spectrum.note_spectrum, good, 0)
    assert expect_value_error(spectrum.note_spectrum, good, -44100)
    assert expect_value_error(spectrum.note_spectrum, good, float("nan"))
    assert expect_value_error(spectrum.note_spectrum,
                              np.zeros((100, 2)), 44100)
    nan_audio = good.copy()
    nan_audio[100] = np.nan
    assert expect_value_error(spectrum.note_spectrum, nan_audio, 44100)
    assert expect_value_error(spectrum.compute_stft, good, 44100, None, 1.0)
    assert expect_value_error(pitch.find_spectral_peaks, [1, 2, 3, 4],
                              [1, 2, 3])
    assert expect_value_error(pitch.detect_pitches, [1, 2, 3, 4], [1, 2, 3, 4],
                              440.0, 0)


def test_empty_and_tiny_input_do_not_crash():
    assert main.transcribe(np.zeros(0, dtype=np.float32), 44100) is None
    assert main.transcribe(np.ones(10, dtype=np.float32), 44100) is None
    rng = np.random.default_rng(1)
    assert main.transcribe(rng.normal(0, 0.1, 1000).astype(np.float32),
                           44100) is None
    assert pitch.find_spectral_peaks([0.0, 1.0], [1.0, 2.0]) == []
    rms, hop = spectrum.frame_rms(np.zeros(5), 44100)
    assert len(rms) == 0 and hop >= 1


# ---------------------------------------------------------------------------
# onsets and the segment API
# ---------------------------------------------------------------------------

def melody(midis, gap, seed, hold=1.2, scale=1.0):
    sr = 44100
    total = int((gap * len(midis) + hold + 0.4) * sr)
    mix = np.zeros(total)
    truth = []
    fade = int(0.08 * sr)
    for k in range(len(midis)):
        audio, _ = synth_piano_note(midis[k], duration=hold, seed=seed + k,
                                    noise_db=-90.0, lead_silence=0.0)
        audio = audio.astype(np.float64)
        audio[-fade:] *= np.linspace(1.0, 0.0, fade)
        start = int((0.2 + k * gap) * sr)
        end = min(start + len(audio), total)
        mix[start:end] += audio[:end - start]
        truth.append(start)
    rng = np.random.default_rng(seed)
    mix = mix / np.max(np.abs(mix)) * 0.5 * scale
    mix = mix + rng.normal(0, 0.5 * scale * 10 ** (-45.0 / 20), total)
    return mix.astype(np.float32), sr, truth


def test_onsets_found_within_40_ms():
    rng = np.random.default_rng(1)
    for gap in (0.4, 0.25, 0.2):
        for trial in range(5):
            midis = []
            for k in range(8):
                midis.append(int(rng.integers(30, 100)))
            audio, sr, truth = melody(midis, gap, trial)
            found = spectrum.find_onsets(audio, sr)
            used = []
            for start in truth:
                for index in range(len(found)):
                    if index not in used and abs(found[index] - start) <= 0.04 * sr:
                        used.append(index)
                        break
            assert len(used) == len(truth), (gap, trial, len(used))
            assert len(found) - len(used) == 0, (gap, trial, len(found))


def test_each_note_of_a_melody_can_be_transcribed_from_its_onset():
    # Each note stops (fades out) before the next one starts. When a
    # previous note is still ringing, the segment holds two notes and the
    # single note detector is no longer the right tool (see the report).
    midis = [48, 60, 72, 55, 67, 84, 40, 91]
    audio, sr, truth = melody(midis, 0.5, 3, hold=0.45)
    onsets = spectrum.find_onsets(audio, sr)
    assert len(onsets) == len(midis)
    for k in range(len(onsets)):
        first = onsets[k] - int(0.03 * sr)
        last = len(audio)
        if k + 1 < len(onsets):
            last = onsets[k + 1] - int(0.03 * sr)
        spec = spectrum.note_spectrum(audio, sr, first, last)
        assert spec is not None
        result = pitch.detect_note(spec[0], spec[1])
        assert result is not None and result.midi == midis[k], (k, midis[k])


def test_spectrogram_axes():
    audio, sr = synth_piano_note(60, duration=2.0, seed=1)
    freqs, times, magnitude = spectrum.compute_spectrogram(audio, sr, 0.05)
    assert magnitude.shape == (len(freqs), len(times))
    assert abs(freqs[-1] - sr / 2) < 1.0
    step = times[1] - times[0]
    assert abs(step - 0.05) < 0.005
    peak_bin = int(np.argmax(magnitude[:, len(times) // 2]))
    assert abs(freqs[peak_bin] - notes.midi_to_freq(60)) < 20.0


def test_detect_pitches_entry_point():
    audio, sr = synth_piano_note(64, seed=2)
    freqs, magnitude = spectrum.note_spectrum(audio, sr)
    found = pitch.detect_pitches(freqs, magnitude, max_notes=1)
    assert len(found) == 1 and found[0].midi == 64
    found = pitch.detect_pitches(freqs, magnitude, max_notes=4)
    assert len(found) >= 1 and found[0].midi == 64


# ---------------------------------------------------------------------------
# notes.py
# ---------------------------------------------------------------------------

def test_notes_conversions():
    for midi in range(notes.PIANO_LOWEST_MIDI, notes.PIANO_HIGHEST_MIDI + 1):
        assert notes.name_to_midi(notes.midi_to_name(midi)) == midi
        freq = notes.midi_to_freq(midi)
        assert notes.describe_frequency(freq)[0] == midi
    assert notes.name_to_midi("A0") == 21
    assert notes.name_to_midi("C8") == 108
    assert notes.name_to_midi("Bb3") == notes.name_to_midi("A#3")
    assert abs(notes.midi_to_freq(21) - 27.5) < 1e-9
    low, high = notes.piano_range_hz()
    assert abs(low - 27.5) < 1e-9 and abs(high - 4186.009) < 0.01


def test_notes_rounding_and_validation():
    # exactly half way between A4 and A#4: always rounds up, never "to even"
    half_way = notes.midi_to_freq(69.5)
    midi, name, cents = notes.describe_frequency(half_way)
    assert midi == 70
    assert notes.round_half_up(2.5) == 3 and notes.round_half_up(3.5) == 4
    assert notes.round_half_up(-0.5) == 0
    for bad in (0, -440.0, float("nan"), float("inf"), "x", None):
        assert expect_value_error(notes.freq_to_midi_float, bad)
    assert expect_value_error(notes.freq_to_midi_float, 440.0, 0)
    assert expect_value_error(notes.name_to_midi, "H4")
    assert expect_value_error(notes.name_to_midi, "C")


def test_notes_staff_and_musicxml():
    assert notes.midi_to_musicxml_pitch(60) == ("C", 0, 4)
    assert notes.midi_to_musicxml_pitch(61) == ("C", 1, 4)
    assert notes.midi_to_musicxml_pitch(21) == ("A", 0, 0)
    assert notes.staff_for_midi(60) == notes.TREBLE_STAFF
    assert notes.staff_for_midi(59) == notes.BASS_STAFF
    assert not notes.is_piano_note(20) and notes.is_piano_note(21)
    assert notes.is_piano_note(108) and not notes.is_piano_note(109)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("octave choice (5 notes x 4 shapes x 6 runs):",
          len(octave_failures()), "failures")
    failures = sample_rate_failures()
    print("all 88 keys at 22.05, 44.1, 48, 96 kHz:", len(failures), "failures",
          failures[:5])
    for duration in (0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50):
        ok, wrong, nothing = short_note_results(duration)
        print("  %3d ms note over 15 keys: %2d ok, %d wrong, %2d nothing %s"
              % (duration * 1000, ok, len(wrong), nothing, wrong[:3]))
    for label, score in non_note_scores().items():
        print("  %-20s -> %s" % (label, "no note" if score is None
                                 else "score %.2f" % score))
    names = []
    for key in sorted(globals().keys()):
        if key.startswith("test_"):
            names.append(key)
    passed = 0
    for key in names:
        try:
            globals()[key]()
            passed += 1
        except AssertionError as problem:
            print("FAILED", key, str(problem)[:150])
    print("%d of %d test functions passed" % (passed, len(names)))
