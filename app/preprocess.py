from pathlib import Path
import subprocess
import sys

from app.config import (
    SAMPLE_RATE,
    CHANNELS,
    INPUT_DIR,
    CLEANED_DIR,
)


def find_input_audio(filename: str | None = None) -> Path:
    """
    Find a specific audio file or the first supported audio file.
    """

    supported_extensions = {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".aac",
    }

    if filename:
        input_file = INPUT_DIR / filename

        if not input_file.exists():
            raise FileNotFoundError(
                f"Input audio not found:\n{input_file}"
            )

        return input_file

    audio_files = sorted(
        [
            file
            for file in INPUT_DIR.iterdir()
            if file.is_file()
            and file.suffix.lower() in supported_extensions
        ]
    )

    if not audio_files:
        raise FileNotFoundError(
            f"No supported audio file found in: {INPUT_DIR}"
        )

    return audio_files[0]


def convert_to_analysis_audio(
    input_file: Path,
    output_file: Path,
) -> Path:

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-vn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    print("\nConverting input audio...")
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        print(result.stderr)

        raise RuntimeError(
            "FFmpeg failed to convert the input audio."
        )

    if not output_file.exists():
        raise RuntimeError(
            "Conversion finished but output file was not created."
        )

    print("Audio conversion successful.")

    return output_file


def prepare_audio(filename: str | None = None) -> Path:

    input_file = find_input_audio(filename)

    output_file = (
        CLEANED_DIR / "analysis_audio.wav"
    )

    return convert_to_analysis_audio(
        input_file,
        output_file,
    )


if __name__ == "__main__":

    filename = None

    if len(sys.argv) > 1:
        filename = sys.argv[1]

    output = prepare_audio(filename)

    print("\n====================================")
    print("PREPROCESSING COMPLETE")
    print("====================================")
    print(f"Analysis audio: {output}")