from pathlib import Path
import csv
import json
import wave

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEPARATED_DIR = PROJECT_ROOT / "separated"
RESULTS_DIR = PROJECT_ROOT / "results"

CSV_FILE = RESULTS_DIR / "speaker_frequency_analysis.csv"
JSON_FILE = RESULTS_DIR / "speaker_frequency_result.json"


# Frequency bands
LOW_FREQ_MIN = 50.0
LOW_FREQ_MAX = 500.0

MID_FREQ_MIN = 500.0
MID_FREQ_MAX = 2000.0

HIGH_FREQ_MIN = 2000.0
HIGH_FREQ_MAX = 4000.0

# FFT analysis
FRAME_MS = 40
HOP_MS = 20

# Minimum useful signal level.
# This is intentionally much lower than the old -45 dB threshold.
MIN_RMS_DBFS = -80.0


def load_wav(path: Path):

    with wave.open(str(path), "rb") as wav:

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()

        raw = wav.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit PCM WAV: {path}"
        )

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    ).astype(np.float64)

    if channels > 1:
        audio = audio.reshape(-1, channels)
        audio = np.mean(audio, axis=1)

    return sample_rate, audio


def dbfs_from_rms(rms):

    if rms <= 0:
        return -120.0

    return float(
        20.0 * np.log10(
            rms / 32768.0
        )
    )


def analyse_frequency(path: Path):

    sample_rate, audio = load_wav(path)

    if len(audio) == 0:
        raise RuntimeError(
            f"Empty audio file: {path}"
        )

    duration = len(audio) / sample_rate

    overall_rms = float(
        np.sqrt(
            np.mean(audio ** 2)
        )
    )

    overall_rms_dbfs = dbfs_from_rms(
        overall_rms
    )

    peak = float(
        np.max(
            np.abs(audio)
        )
    )

    frame_length = max(
        1,
        int(
            sample_rate
            * FRAME_MS
            / 1000.0
        )
    )

    hop_length = max(
        1,
        int(
            sample_rate
            * HOP_MS
            / 1000.0
        )
    )

    if len(audio) < frame_length:

        padded = np.zeros(
            frame_length,
            dtype=np.float64,
        )

        padded[:len(audio)] = audio
        audio = padded

    window = np.hanning(
        frame_length
    )

    total_low_energy = 0.0
    total_mid_energy = 0.0
    total_high_energy = 0.0
    total_voice_energy = 0.0

    active_frames = 0
    total_frames = 0

    dominant_frequencies = []

    for start in range(
        0,
        len(audio) - frame_length + 1,
        hop_length,
    ):

        frame = audio[
            start:start + frame_length
        ]

        rms = float(
            np.sqrt(
                np.mean(frame ** 2)
            )
        )

        rms_dbfs = dbfs_from_rms(
            rms
        )

        total_frames += 1

        # Adaptive signal detection.
        # We do NOT use the old fixed -45 dB threshold.
        if rms_dbfs >= MIN_RMS_DBFS:

            active_frames += 1

        windowed = frame * window

        spectrum = np.fft.rfft(
            windowed
        )

        frequencies = np.fft.rfftfreq(
            frame_length,
            d=1.0 / sample_rate,
        )

        power = (
            np.abs(spectrum) ** 2
        )

        low_mask = (
            (frequencies >= LOW_FREQ_MIN)
            &
            (frequencies < LOW_FREQ_MAX)
        )

        mid_mask = (
            (frequencies >= MID_FREQ_MIN)
            &
            (frequencies < MID_FREQ_MAX)
        )

        high_mask = (
            (frequencies >= HIGH_FREQ_MIN)
            &
            (frequencies <= HIGH_FREQ_MAX)
        )

        voice_mask = (
            (frequencies >= LOW_FREQ_MIN)
            &
            (frequencies <= HIGH_FREQ_MAX)
        )

        low_energy = float(
            np.sum(
                power[low_mask]
            )
        )

        mid_energy = float(
            np.sum(
                power[mid_mask]
            )
        )

        high_energy = float(
            np.sum(
                power[high_mask]
            )
        )

        voice_energy = float(
            np.sum(
                power[voice_mask]
            )
        )

        total_low_energy += low_energy
        total_mid_energy += mid_energy
        total_high_energy += high_energy
        total_voice_energy += voice_energy

        if voice_energy > 0:

            voice_frequencies = frequencies[
                voice_mask
            ]

            voice_power = power[
                voice_mask
            ]

            dominant_index = int(
                np.argmax(
                    voice_power
                )
            )

            dominant_frequency = float(
                voice_frequencies[
                    dominant_index
                ]
            )

            dominant_frequencies.append(
                dominant_frequency
            )

    if total_voice_energy > 0:

        low_percentage = (
            total_low_energy
            / total_voice_energy
            * 100.0
        )

        mid_percentage = (
            total_mid_energy
            / total_voice_energy
            * 100.0
        )

        high_percentage = (
            total_high_energy
            / total_voice_energy
            * 100.0
        )

    else:

        low_percentage = 0.0
        mid_percentage = 0.0
        high_percentage = 0.0

    if dominant_frequencies:

        median_dominant_frequency = float(
            np.median(
                dominant_frequencies
            )
        )

        mean_dominant_frequency = float(
            np.mean(
                dominant_frequencies
            )
        )

    else:

        median_dominant_frequency = 0.0
        mean_dominant_frequency = 0.0

    if total_frames > 0:

        activity_percentage = (
            active_frames
            / total_frames
            * 100.0
        )

    else:

        activity_percentage = 0.0

    # Frequency classification.
    if total_voice_energy <= 0:

        classification = "NO_SIGNAL"

    elif low_percentage >= 55.0:

        classification = "LOW_FREQUENCY_DOMINANT"

    elif high_percentage >= 35.0:

        classification = "HIGH_FREQUENCY_DOMINANT"

    elif low_percentage >= 35.0:

        classification = "LOW_FREQUENCY_VOICE"

    else:

        classification = "VOICE"

    return {
        "file": path.name,
        "duration_sec": round(
            duration,
            3,
        ),
        "sample_rate": sample_rate,
        "peak": round(
            peak,
            3,
        ),
        "rms": round(
            overall_rms,
            3,
        ),
        "rms_dbfs": round(
            overall_rms_dbfs,
            3,
        ),
        "total_frames": total_frames,
        "active_frames": active_frames,
        "activity_percentage": round(
            activity_percentage,
            3,
        ),
        "low_frequency_percentage": round(
            low_percentage,
            3,
        ),
        "mid_frequency_percentage": round(
            mid_percentage,
            3,
        ),
        "high_frequency_percentage": round(
            high_percentage,
            3,
        ),
        "mean_dominant_frequency_hz": round(
            mean_dominant_frequency,
            3,
        ),
        "median_dominant_frequency_hz": round(
            median_dominant_frequency,
            3,
        ),
        "classification": classification,
    }


def save_results(results):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "file",
        "duration_sec",
        "sample_rate",
        "peak",
        "rms",
        "rms_dbfs",
        "total_frames",
        "active_frames",
        "activity_percentage",
        "low_frequency_percentage",
        "mid_frequency_percentage",
        "high_frequency_percentage",
        "mean_dominant_frequency_hz",
        "median_dominant_frequency_hz",
        "classification",
    ]

    with open(
        CSV_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:
            writer.writerow(result)

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "speaker_count_analyzed": len(results),
                "speakers": results,
            },
            file,
            indent=2,
        )


def main():

    print("=" * 70)
    print(
        "ADAPTIVE SEPARATED SPEAKER FREQUENCY ANALYSIS"
    )
    print("=" * 70)

    speaker_files = sorted(
        SEPARATED_DIR.glob(
            "speaker_*.wav"
        )
    )

    if not speaker_files:

        raise FileNotFoundError(
            f"No separated speaker files found:\n"
            f"{SEPARATED_DIR}"
        )

    results = []

    for speaker_file in speaker_files:

        print()
        print(
            f"Analysing: {speaker_file.name}"
        )

        result = analyse_frequency(
            speaker_file
        )

        results.append(result)

        print(
            f"  Duration              : "
            f"{result['duration_sec']:.3f} sec"
        )

        print(
            f"  RMS                   : "
            f"{result['rms']:.3f}"
        )

        print(
            f"  RMS dBFS              : "
            f"{result['rms_dbfs']:.2f} dB"
        )

        print(
            f"  Activity              : "
            f"{result['activity_percentage']:.2f}%"
        )

        print(
            f"  Low  (50-500 Hz)      : "
            f"{result['low_frequency_percentage']:.2f}%"
        )

        print(
            f"  Mid  (500-2000 Hz)    : "
            f"{result['mid_frequency_percentage']:.2f}%"
        )

        print(
            f"  High (2000-4000 Hz)   : "
            f"{result['high_frequency_percentage']:.2f}%"
        )

        print(
            f"  Dominant frequency    : "
            f"{result['median_dominant_frequency_hz']:.2f} Hz"
        )

        print(
            f"  Classification         : "
            f"{result['classification']}"
        )

    save_results(results)

    print()
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Separated speakers analysed: "
        f"{len(results)}"
    )

    print()

    for result in results:

        print(
            f"{result['file']}: "
            f"{result['classification']} | "
            f"Low={result['low_frequency_percentage']:.2f}% | "
            f"High={result['high_frequency_percentage']:.2f}%"
        )

    print()
    print(
        f"CSV: {CSV_FILE}"
    )

    print(
        f"JSON: {JSON_FILE}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()