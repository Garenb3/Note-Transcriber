from pathlib import Path


def test():

    # Specify the directory path
    dir_path = Path("note_recordings")

    # Loop through all items in the directory
    for entry in dir_path.iterdir():
        if entry.is_file():  # Filter out subdirectories
            name = str(entry)
            if "#" in name and name[18] == "#":
                letters = list(name)
                letters[18] = letters[17]
                letters[17] = "#"
                new_name = "".join(letters)
                new_path = new_name
                entry.rename(new_path)


if __name__ == "__main__":
    test()