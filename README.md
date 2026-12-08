# Note transcriber

Milestone 1: hear ONE piano note and print its name.

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Use

```powershell
python main.py --list-devices          # find your microphone number
python main.py --record 3              # record 3 s, play
python main.py --record 3 --save a.wav # keep the recording
python main.py --file a.wav            # analyse a saved file
python main.py --record 3 --debug      # show partials and candidate scores
```

Output looks like:

```
Note:       A3
Frequency:  221.27 Hz  (+10.0 cents)
Confidence: 0.95
```

Play the note, let it ring for about a second, and keep the room quiet.

## One note or a chord

`main.py` decides by itself whether one note or several were played. Use
`--note` or `--chord` to force one. `python test_note_or_chord.py` checks the
decision on all the recordings.

Known limits: two notes an octave or a twelfth apart look like one note, and
a few very low or very high single notes are still reported as chords.

## Tests

```powershell
python tests\test_pitch.py     # report over all 88 keys, 3 conditions, 3 detunings
pytest tests
```

The tests use synthetic piano-like notes (stretched partials, decay, weak
bass fundamentals, hammer noise, background noise, laptop-mic high-pass).
They do not replace testing with a real piano.

## How it works

1. `audio_io.py`   record (sounddevice) / load (soundfile), mono float32
2. `spectrum.py`   find the steady part of the note, STFT with SciPy,
                   average the spectrum over its frames
3. `pitch.py`      pick spectral peaks, try candidate fundamentals, score by
                   how well their harmonic series explains the peaks, then
                   refine f0 with a line fit (handles piano inharmonicity
                   and a missing fundamental)
4. `notes.py`      frequency -> MIDI -> note name + cents
5. `main.py`       command line

`spectrum.compute_stft` already returns (freqs, times, magnitude), which is
what the Qt time-frequency plot will use later.
