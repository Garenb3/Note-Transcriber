from pathlib import Path
from audio_io import load_file
from main import transcribe


def test():

    # Specify the directory path
    dir_path = Path("note_recordings_without_enhancement")

    count = 0
    # Loop through all items in the directory
    with open("results.txt", "w") as f:
        for entry in dir_path.iterdir():
            if entry.is_file():  # Filter out subdirectories
                note = str(entry).split("\\")[1].split(".wav")[0]
                audio, sample_rate = load_file(entry)
                result = transcribe(audio, sample_rate)
                if result.name != note:
                    f.write(f"Expected: {note}. Got:\n")
                    f.write("Note:       %s\n" % result.name)
                    f.write("Frequency:  %.2f Hz  (%+.1f cents)\n" % (result.freq, result.cents))
                    f.write("Confidence: %.2f\n" % result.confidence)
                    f.write("Matched partials:\n")
                    for harmonic, peak in result.partials:
                        f.write("  h%-2d  %8.2f Hz   amp %.4f\n" % (harmonic, peak.freq,
                                                                peak.amp))
                    f.write("Inharmonicity B = %.2e\n" % result.inharmonicity)
                    f.write("\n\n")
                else:
                    count += 1
        f.write(f"{count}/88 transcribed correctly\n")


if __name__ == "__main__":
    test()
            
