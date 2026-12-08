"""Piano note and chord transcriber.

Examples (PowerShell):
    python main.py --list-devices
    python main.py --record 3
    python main.py --record 3 --save my_note.wav
    python main.py --file my_note.wav

It decides by itself whether one note or a chord was played; --note and
--chord force one or the other.
"""

import argparse
import sys
import time

import numpy as np

import audio_io
import chords
import notes
import pitch
import spectrum


# An onset counts as the key press if the sound after it is at least this
# fraction of the loudest sound after any onset.
ONSET_SUBSTANTIAL = 0.5


def has_onset(audio, sample_rate):
    """True if something was struck. A steady sound (a fan, hum) has no onset."""
    if len(spectrum.find_onsets(audio, sample_rate)) > 0:
        return True
    if spectrum.loudness_rise(audio, sample_rate) >= spectrum.LOUDNESS_RISE_MIN:
        return True
    return spectrum.starts_on_attack(audio, sample_rate)


def note_onset(audio, sample_rate):
    """Sample of the key press to analyse, or None if no onset was found.

    Several onsets can be found: a click, the end of an earlier sound, or
    swells and flutter after the key press (a sustained note that the
    microphone's noise processing makes pump up and down). A key press is
    recognised by its jump from quiet to loud, so among the onsets that are
    followed by a substantial sound (at least half of the loudest one) the
    one with the biggest rise in loudness is taken.
    """
    onsets = spectrum.find_onsets(audio, sample_rate)
    if len(onsets) == 0:
        return None
    rms, hop = spectrum.frame_rms(audio, sample_rate)
    smooth = spectrum.smooth_loudness(rms)
    reach = int(0.3 * sample_rate / hop)
    typical = float(np.median(smooth))

    levels = []
    rises = []
    for onset in onsets:
        first = onset // hop
        level = 0.0
        for i in range(first, min(len(smooth), first + reach)):
            if smooth[i] > level:
                level = smooth[i]
        levels.append(level)

        # loudness just before the onset (the quietest moment of the 0.15 s
        # that end 0.03 s before it); an onset at the very start has none
        before_end = first - int(0.03 * sample_rate / hop)
        before_start = first - int(0.15 * sample_rate / hop)
        if before_start < 0 or before_end <= before_start:
            before = typical
        else:
            before = float(np.min(smooth[before_start:before_end]))
        if before < 0.3 * spectrum.SILENCE_RMS:
            before = 0.3 * spectrum.SILENCE_RMS
        rises.append(level / before)
    loudest = max(levels)

    best = -1
    for i in range(len(onsets)):
        if levels[i] < ONSET_SUBSTANTIAL * loudest:
            continue
        if best < 0 or rises[i] > rises[best]:
            best = i
    return onsets[best]


def note_start(audio, sample_rate):
    """Sample where the analysis of the note should begin (0 if no onset).

    Start half a window before the key press, so the centre of the first
    analysis window (where a tapered window sees best) falls on the attack.
    Starting exactly at the attack lost most of a fast-fading high note.
    """
    onset = note_onset(audio, sample_rate)
    if onset is None:
        return 0
    start = onset - int(0.5 * spectrum.STFT_WINDOW_SECONDS * sample_rate)
    if start < 0:
        start = 0
    return start


def background_peaks(audio, sample_rate):
    """Peaks of the steady sound before the note (a fan, a hum), or None
    when the recording does not start with enough quiet to measure it."""
    onset = note_onset(audio, sample_rate)
    if onset is None:
        return None
    found = spectrum.background_spectrum(audio, sample_rate, onset)
    if found is None:
        return None
    return pitch.find_spectral_peaks(found[0], found[1])


def transcribe(audio, sample_rate, a4=440.0, debug=False, require_onset=True,
               subtract_background=True, min_confidence=pitch.MIN_CONFIDENCE):
    """Audio in, PitchResult out (or None if no note was found).

    A result below min_confidence is refused (None): in the tests every
    wrong note had a lower score than every right one. Pass 0 to see it.
    """
    if require_onset and not has_onset(audio, sample_rate):
        return None
    start = note_start(audio, sample_rate)
    background = None
    if subtract_background:
        background = background_peaks(audio, sample_rate)

    result = None
    spectrum_found = spectrum.note_spectrum(audio, sample_rate, start)
    if spectrum_found is not None:
        freqs, magnitude = spectrum_found
        result = pitch.detect_note(freqs, magnitude, a4, debug, background,
                                   min_confidence)

    # Low notes (or no answer yet): look at a longer piece of the note.
    # Their partials are close together and a longer look separates them.
    if result is None or result.freq < pitch.COMB_MAX_F0:
        longer = spectrum.note_spectrum(
            audio, sample_rate, start,
            max_seconds=spectrum.LOW_NOTE_ANALYSIS_SECONDS)
        if longer is not None:
            second = pitch.detect_note(longer[0], longer[1], a4, debug,
                                       background, min_confidence)
            if second is not None and second.freq < pitch.COMB_MAX_F0:
                if result is None or second.confidence >= result.confidence:
                    result = second
    return result


def transcribe_chord(audio, sample_rate, a4=440.0, debug=False,
                     require_onset=True):
    """Audio in, list of PitchResult out (lowest note first, may be empty)."""
    if require_onset and not has_onset(audio, sample_rate):
        return []
    start = note_start(audio, sample_rate)
    result = spectrum.note_spectrum(audio, sample_rate, start)
    if result is None:
        return []
    freqs, magnitude = result
    found = chords.detect_chord(freqs, magnitude, a4, debug=debug)

    # very low notes: look again, longer and with a finer resolution
    if len(found) > 0 and found[0].freq < chords.LOW_CHORD_FREQ:
        longer = spectrum.note_spectrum(
            audio, sample_rate, start,
            max_seconds=spectrum.LOW_NOTE_ANALYSIS_SECONDS,
            window_seconds=spectrum.LOW_CHORD_WINDOW_SECONDS)
        if longer is not None:
            second = chords.detect_chord(longer[0], longer[1], a4,
                                         debug=debug)
            found = chords.better_low_chord(found, second, longer[0],
                                            longer[1])
    return found


def transcribe_auto(audio, sample_rate, a4=440.0, debug=False,
                    require_onset=True):
    """Decide whether one note or several were played. Returns a list of
    PitchResult (one entry for a single note, empty if nothing was found).
    """
    if require_onset and not has_onset(audio, sample_rate):
        return []
    found = transcribe_chord(audio, sample_rate, a4, debug, False)

    if len(found) >= 2:
        # the best single note, however unsure: for a chord it is unsure
        best = transcribe(audio, sample_rate, a4, False, False,
                          min_confidence=0.0)
        if best is None:
            return found
        freqs, magnitude = spectrum.note_spectrum(
            audio, sample_rate, note_start(audio, sample_rate))
        peaks = pitch.find_spectral_peaks(freqs, magnitude)
        peaks = pitch.remove_background_peaks(
            peaks, background_peaks(audio, sample_rate))
        if chords.sounds_like_several(best, peaks, debug):
            return found

    single = transcribe(audio, sample_rate, a4, debug, False)
    if single is None:
        return []
    return [single]


def print_background(audio, sample_rate):
    """Show the steady sounds heard before the note (a fan, a hum)."""
    lines = background_peaks(audio, sample_rate)
    if lines is None:
        print("Background: not measured (stay quiet for half a second "
              "before pressing the key).")
        return
    if len(lines) == 0:
        print("Background: no steady tones.")
        return
    lines = sorted(lines, key=lambda p: p.amp, reverse=True)[:6]
    names = []
    for line in lines:
        names.append("%.0f Hz" % line.freq)
    print("Background (heard before the note): " + ", ".join(names))


def print_result(result):
    print()
    print("Note:       %s" % result.name)
    print("Frequency:  %.2f Hz  (%+.1f cents)" % (result.freq, result.cents))
    print("Confidence: %.2f" % result.confidence)
    if not notes.is_piano_note(result.midi):
        print("Warning: this is outside the range of a piano (A0 to C8).")
    if result.confidence < 0.2:
        print("Warning: very uncertain, this may not be a clear single note.")
    elif result.confidence < 0.5:
        print("Warning: low confidence, try again closer to the microphone.")


def print_chord(found):
    """Print the notes of a chord, lowest first, and its name if known."""
    midis = []
    for result in found:
        midis.append(result.midi)

    print()
    print("Notes: %s" % " ".join([r.name for r in found]))
    for result in found:
        print("  %-4s %8.2f Hz  (%+.1f cents)" % (result.name, result.freq,
                                                  result.cents))
    chord_name = chords.name_chord(midis)
    if chord_name is not None:
        print("Chord: %s" % chord_name)
    if len(found) >= 2 and found[0].midi < 36:
        print("Note: very low notes close together (a semitone apart) can "
              "blend into one.")


def main():
    parser = argparse.ArgumentParser(description="Piano note and chord transcriber")
    parser.add_argument("--record", type=float, metavar="SECONDS",
                        help="record from the microphone for this long")
    parser.add_argument("--file", metavar="PATH",
                        help="analyse an existing audio file instead")
    parser.add_argument("--save", metavar="PATH",
                        help="save the recording to this wav file")
    parser.add_argument("--list-devices", action="store_true",
                        help="show the available input devices and exit")
    parser.add_argument("--device", type=int, default=None,
                        help="input device number (see --list-devices)")
    parser.add_argument("--a4", type=float, default=440.0,
                        help="tuning reference for A4 in Hz (default 440)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--note", action="store_true",
                      help="assume a single note (skip the decision)")
    mode.add_argument("--chord", action="store_true",
                      help="assume several notes played together")
    parser.add_argument("--no-onset-check", action="store_true",
                        help="analyse even if no key press (attack) is found")
    parser.add_argument("--debug", action="store_true",
                        help="print the spectral peaks and candidate scores")
    args = parser.parse_args()

    if args.list_devices:
        audio_io.list_input_devices()
        return 0

    if args.file:
        audio, sample_rate = audio_io.load_file(args.file)
    elif args.record:
        print("Get ready, recording starts in 1 second...")
        time.sleep(1)
        print("Recording for %.1f s: play now." % args.record)
        audio, sample_rate = audio_io.record(args.record, device=args.device)
        print("Done.")
        # always keep the recording so a bad result can be analysed again
        save_path = args.save
        if save_path is None:
            save_path = "last_recording.wav"
        audio_io.save_file(save_path, audio, sample_rate)
        print("Saved to %s" % save_path)
    else:
        parser.print_help()
        return 1

    levels, hop = spectrum.frame_rms(audio, sample_rate)
    peak_level = 0.0
    if len(levels) > 0:
        peak_level = float(levels.max())
    print("Input level: peak RMS %.4f" % peak_level)
    print_background(audio, sample_rate)

    if args.chord:
        found = transcribe_chord(audio, sample_rate, args.a4, args.debug,
                                 not args.no_onset_check)
        if len(found) == 0:
            print("Could not find any notes. Play the notes together, let "
                  "them ring for about a second, and try again.")
            return 1
        print_chord(found)
        return 0

    result = None
    if args.note:
        result = transcribe(audio, sample_rate, args.a4, args.debug,
                            not args.no_onset_check)
    else:
        found = transcribe_auto(audio, sample_rate, args.a4, args.debug,
                                not args.no_onset_check)
        if len(found) > 1:
            print_chord(found)
            return 0
        if len(found) == 1:
            result = found[0]
    if result is None:
        if peak_level < spectrum.SILENCE_RMS:
            print("Nothing heard. Raise the microphone input volume in the "
                  "Windows sound settings, or play closer to the microphone.")
        else:
            print("Could not find a note with enough certainty (no key press "
                  "was detected, or the sound was not a clear note). Play "
                  "one note, let it ring for about a second, and try again. "
                  "If you did play, retry with --no-onset-check.")
        return 1

    if args.debug:
        print()
        print("Matched partials:")
        for harmonic, peak in result.partials:
            print("  h%-2d  %8.2f Hz   amp %.4f" % (harmonic, peak.freq,
                                                     peak.amp))
        print("Inharmonicity B = %.2e" % result.inharmonicity)

    print_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())