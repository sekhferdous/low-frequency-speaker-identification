from pathlib import Path
import json
import wave

import numpy as np

from app.config import CLEANED_DIR, RESULTS_DIR


INPUT_AUDIO = CLEANED_DIR / "analysis_audio.wav"
DIARIZATION_FILE = RESULTS_DIR / "diarization_result.json"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "separated"


def load_audio(path: Path):

    with wave.open(str(path), "rb") as wav:

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()

        raw = wav.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit PCM WAV, got {sample_width}-byte samples."
        )

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    )

    if channels > 1:
        audio = audio.reshape(
            -1,
            channels,
        )

    return sample_rate, channels, audio


def save_audio(
    path: Path,
    sample_rate: int,
    channels: int,
    audio,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    audio = np.asarray(
        audio,
        dtype=np.int16,
    )

    with wave.open(str(path), "wb") as wav:

        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)

        wav.writeframes(
            audio.tobytes()
        )


def concatenate_speaker_segments(
    audio,
    sample_rate,
    segments,
):

    pieces = []

    total_samples = len(audio)

    for segment in segments:

        start_sample = int(
            round(
                segment["start"]
                * sample_rate
            )
        )

        end_sample = int(
            round(
                segment["end"]
                * sample_rate
            )
        )

        start_sample = max(
            0,
            min(
                start_sample,
                total_samples,
            ),
        )

        end_sample = max(
            0,
            min(
                end_sample,
                total_samples,
            ),
        )

        if end_sample <= start_sample:
            continue

        piece = audio[
            start_sample:end_sample
        ]

        pieces.append(
            piece.copy()
        )

    if not pieces:

        if audio.ndim == 1:
            return np.array(
                [],
                dtype=np.int16,
            )

        return np.empty(
            (0, audio.shape[1]),
            dtype=np.int16,
        )

    return np.concatenate(
        pieces,
        axis=0,
    )


def split_speakers():

    if not INPUT_AUDIO.exists():
        raise FileNotFoundError(
            f"Input audio not found:\n{INPUT_AUDIO}"
        )

    if not DIARIZATION_FILE.exists():
        raise FileNotFoundError(
            f"Diarization result not found:\n{DIARIZATION_FILE}"
        )

    with open(
        DIARIZATION_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        diarization = json.load(file)

    sample_rate, channels, audio = load_audio(
        INPUT_AUDIO
    )

    speakers = diarization.get(
        "speakers",
        {},
    )

    if not speakers:
        raise RuntimeError(
            "No speakers found in diarization result."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("SPEAKER AUDIO EXTRACTION")
    print("=" * 70)

    print()
    print(f"Input audio: {INPUT_AUDIO}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Detected speakers: {len(speakers)}")
    print()

    # Remove old speaker files
    for old_file in OUTPUT_DIR.glob(
        "speaker_*.wav"
    ):
        old_file.unlink()

    for index, (
        speaker_name,
        information,
    ) in enumerate(
        speakers.items(),
        start=1,
    ):

        segments = information[
            "segments"
        ]

        speaker_audio = concatenate_speaker_segments(
            audio,
            sample_rate,
            segments,
        )

        output_file = (
            OUTPUT_DIR
            / f"speaker_{index:02d}.wav"
        )

        save_audio(
            output_file,
            sample_rate,
            channels,
            speaker_audio,
        )

        extracted_duration = (
            len(speaker_audio)
            / sample_rate
        )

        peak = int(
            np.max(
                np.abs(
                    speaker_audio
                )
            )
        ) if len(speaker_audio) else 0

        rms = float(
            np.sqrt(
                np.mean(
                    speaker_audio.astype(
                        np.float64
                    ) ** 2
                )
            )
        ) if len(speaker_audio) else 0.0

        print(
            f"{speaker_name}"
        )

        print(
            f"  Segments       : {len(segments)}"
        )

        print(
            f"  Diarized time  : "
            f"{information['total_duration']:.3f} sec"
        )

        print(
            f"  Extracted time : "
            f"{extracted_duration:.3f} sec"
        )

        print(
            f"  Peak           : {peak}"
        )

        print(
            f"  RMS            : {rms:.2f}"
        )

        print(
            f"  Output         : {output_file}"
        )

        print()

    print("=" * 70)
    print("SPEAKER EXTRACTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    split_speakers()