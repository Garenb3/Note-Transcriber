# Graph Report - note-transcriber  (2026-12-06)

## Corpus Check
- 17 files · ~14,734 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 1 file(s) not represented in the graph (top: (none) 1)

## Summary
- 236 nodes · 517 edges · 7 communities
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS · INFERRED: 1 edges (avg confidence: 0.95)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `8683c970`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- pitch.py
- main.py
- numpy
- notes.py
- spectrum.py
- test_robustness.py
- test_chords.py

## God Nodes (most connected - your core abstractions)
1. `transcribe()` - 22 edges
2. `synth_piano_note()` - 20 edges
3. `main()` - 13 edges
4. `detect_note()` - 13 edges
5. `midi_to_name()` - 12 edges
6. `detect_chord()` - 11 edges
7. `midi_to_freq()` - 11 edges
8. `validate_audio()` - 11 edges
9. `describe_frequency()` - 10 edges
10. `find_spectral_peaks()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `How it works` --references--> `compute_stft()`  [INFERRED]
  README.md → spectrum.py
- `test_fan_alone_is_not_a_note()` --calls--> `transcribe()`  [EXTRACTED]
  tests/test_fans.py → main.py
- `test_note_over_fan_is_found()` --calls--> `transcribe()`  [EXTRACTED]
  tests/test_fans.py → main.py
- `run_condition()` --calls--> `transcribe()`  [EXTRACTED]
  tests/test_high_notes.py → main.py
- `run_all()` --calls--> `transcribe()`  [EXTRACTED]
  tests/test_pitch.py → main.py

## Import Cycles
- None detected.

## Communities (7 total, 0 thin omitted)

### Community 0 - "pitch.py"
Cohesion: 0.07
Nodes (26): copy_peaks(), detect_chord(), is_harmonic_of_found(), own_amplitude(), Peak, strength_of(), subtract_note(), build_result() (+18 more)

### Community 1 - "main.py"
Cohesion: 0.09
Nodes (16): list_input_devices(), load_file(), record(), save_file(), background_peaks(), has_onset(), main(), note_onset() (+8 more)

### Community 2 - "numpy"
Cohesion: 0.11
Nodes (18): inharmonicity(), synth_piano_note(), make_fan(), test_fan_alone_is_not_a_note(), test_note_over_fan_is_found(), make_high_note(), run_condition(), test_high_notes() (+10 more)

### Community 3 - "notes.py"
Cohesion: 0.08
Nodes (16): check_positive(), describe_frequency(), expected_stretch_cents(), freq_to_midi_float(), is_piano_note(), midi_to_freq(), midi_to_musicxml_pitch(), midi_to_name() (+8 more)

### Community 4 - "spectrum.py"
Cohesion: 0.09
Nodes (18): How it works, Note transcriber, Setup (PowerShell), Tests, Use, background_segment(), background_spectrum(), compute_spectrogram() (+10 more)

### Community 5 - "test_robustness.py"
Cohesion: 0.12
Nodes (19): detect_pitches(), find_onsets(), expect_value_error(), harmonic_shapes(), melody(), non_note_scores(), octave_failures(), sample_rate_failures() (+11 more)

### Community 6 - "test_chords.py"
Cohesion: 0.21
Nodes (7): name_chord(), build_cases(), evaluate(), make_chord(), test_chords(), test_naming(), triad_shapes()

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `transcribe()` connect `main.py` to `pitch.py`, `numpy`, `spectrum.py`, `test_robustness.py`?**
  _High betweenness centrality (0.070) - this node is a cross-community bridge._
- **Should `pitch.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06666666666666667 - nodes in this community are weakly interconnected._
- **Why does `compute_stft()` connect `spectrum.py` to `numpy`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Should `main.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08771929824561403 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.10510510510510511 - nodes in this community are weakly interconnected._
- **Should `notes.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08199643493761141 - nodes in this community are weakly interconnected._
- **Should `spectrum.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0928030303030303 - nodes in this community are weakly interconnected._