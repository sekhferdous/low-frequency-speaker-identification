from pathlib import Path
import csv
import math
import wave

import numpy as np

from app.config import (
    CLEANED_DIR,
    RESULTS_DIR,
    SAMPLE_RATE,
    FRAME_MS,
    HOP_MS,
    LOW_FREQ_MIN,
    LOW_FREQ_MAX,
    VOICE_FREQ_MIN,
    VOICE_FREQ_MAX,
)


INPUT_FILE = CLEANED_DIR / "analysis_audio.wav"
OUTPUT_CSV = RESULTS_DIR / "frequency_analysis.csv"


def load_audio(path: Path):
    """Load 16-bit PCM mono WAV."""

    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()

        raw = wav.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit PCM WAV, got sample width={sample_width}"
        )

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    ).astype(np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    audio /= 32768.0

    return sample_rate, audio


def db_from_energy(energy: float) -> float:
    """Convert energy to dB."""

    if energy <= 1e-12:
        return -120.0

    return 10.0 * math.log10(energy)


def analyse_frame(
    frame: np.ndarray,
    sample_rate: int,
):
    """
    Analyse one audio frame.

    Returns:
        total energy
        low-frequency energy
        voice-band energy
        low-frequency ratio
    """

    if len(frame) == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Remove DC offset.
    frame = frame - np.mean(frame)

    # Apply Hann window.
    window = np.hanning(len(frame))

    windowed = frame * window

    # FFT.
    spectrum = np.fft.rfft(windowed)

    frequencies = np.fft.rfftfreq(
        len(windowed),
        d=1.0 / sample_rate,
    )

    power = np.abs(spectrum) ** 2

    # Total energy.
    total_energy = float(np.mean(frame ** 2))

    # Low-frequency mask.
    low_mask = (
        (frequencies >= LOW_FREQ_MIN)
        & (frequencies <= LOW_FREQ_MAX)
    )

    # Voice-band mask.
    voice_mask = (
        (frequencies >= VOICE_FREQ_MIN)
        & (frequencies <= VOICE_FREQ_MAX)
    )

    low_energy = float(
        np.sum(power[low_mask])
    )

    voice_energy = float(
        np.sum(power[voice_mask])
    )

    if voice_energy <= 1e-12:
        low_ratio = 0.0
    else:
        low_ratio = low_energy / voice_energy

    return (
        total_energy,
        low_energy,
        voice_energy,
        low_ratio,
    )


def analyse_audio():
    """Analyse the complete audio frame-by-frame."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input audio not found:\n{INPUT_FILE}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sample_rate, audio = load_audio(
        INPUT_FILE
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, "
            f"got {sample_rate} Hz"
        )

    frame_size = int(
        sample_rate * FRAME_MS / 1000
    )

    hop_size = int(
        sample_rate * HOP_MS / 1000
    )

    rows = []

    position = 0

    frame_number = 0

    while position + frame_size <= len(audio):

        frame = audio[
            position:
            position + frame_size
        ]

        (
            total_energy,
            low_energy,
            voice_energy,
            low_ratio,
        ) = analyse_frame(
            frame,
            sample_rate,
        )

        energy_db = db_from_energy(
            total_energy
        )

        start_time = position / sample_rate

        end_time = (
            position + frame_size
        ) / sample_rate

        rows.append(
            {
                "frame": frame_number,
                "start": start_time,
                "end": end_time,
                "energy_db": energy_db,
                "low_energy": low_energy,
                "voice_energy": voice_energy,
                "low_ratio": low_ratio,
            }
        )

        position += hop_size
        frame_number += 1

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame",
                "start",
                "end",
                "energy_db",
                "low_energy",
                "voice_energy",
                "low_ratio",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":

    print("=" * 60)
    print("LOW-FREQUENCY FREQUENCY ANALYSIS")
    print("=" * 60)

    rows = analyse_audio()

    print()
    print(f"Audio: {INPUT_FILE}")
    print(f"Frames analysed: {len(rows)}")
    print(f"Frame size: {FRAME_MS} ms")
    print(f"Hop size: {HOP_MS} ms")
    print(
        f"Low-frequency range: "
        f"{LOW_FREQ_MIN}-{LOW_FREQ_MAX} Hz"
    )
    print(
        f"Voice range: "
        f"{VOICE_FREQ_MIN}-{VOICE_FREQ_MAX} Hz"
    )

    if rows:
        ratios = [
            row["low_ratio"]
            for row in rows
        ]

        print(
            f"Maximum low-frequency ratio: "
            f"{max(ratios):.4f}"
        )

        print(
            f"Average low-frequency ratio: "
            f"{np.mean(ratios):.4f}"
        )

    print()
    print(f"CSV saved to: {OUTPUT_CSV}")
    print("=" * 60)