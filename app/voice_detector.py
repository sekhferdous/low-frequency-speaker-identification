from pathlib import Path
import csv

from app.config import (
    RESULTS_DIR,
    ENERGY_THRESHOLD_DB,
    LOW_FREQ_RATIO_THRESHOLD,
    MIN_SEGMENT_DURATION,
    MERGE_GAP,
)


INPUT_CSV = RESULTS_DIR / "frequency_analysis.csv"
OUTPUT_CSV = RESULTS_DIR / "low_frequency_frames.csv"
OUTPUT_JSON = RESULTS_DIR / "low_frequency_segments.json"


def load_frequency_analysis():
    """Load frame-level frequency analysis."""

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Frequency analysis file not found:\n{INPUT_CSV}"
        )

    rows = []

    with open(
        INPUT_CSV,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            rows.append(
                {
                    "frame": int(row["frame"]),
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "energy_db": float(row["energy_db"]),
                    "low_energy": float(row["low_energy"]),
                    "voice_energy": float(row["voice_energy"]),
                    "low_ratio": float(row["low_ratio"]),
                }
            )

    return rows


def classify_frames(rows):
    """
    Classify each frame.

    A frame is considered a possible low-frequency voice frame
    only when BOTH conditions are satisfied:

        1. Enough audio energy exists.
        2. Low-frequency ratio is sufficiently high.
    """

    classified = []

    for row in rows:

        voice_present = (
            row["energy_db"]
            >= ENERGY_THRESHOLD_DB
        )

        low_frequency_dominant = (
            row["low_ratio"]
            >= LOW_FREQ_RATIO_THRESHOLD
        )

        low_frequency_voice = (
            voice_present
            and low_frequency_dominant
        )

        item = dict(row)

        item["voice_present"] = voice_present

        item["low_frequency_dominant"] = (
            low_frequency_dominant
        )

        item["low_frequency_voice"] = (
            low_frequency_voice
        )

        classified.append(item)

    return classified


def save_classified_frames(rows):
    """Save frame-level classification."""

    fieldnames = [
        "frame",
        "start",
        "end",
        "energy_db",
        "low_energy",
        "voice_energy",
        "low_ratio",
        "voice_present",
        "low_frequency_dominant",
        "low_frequency_voice",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def merge_regions(rows):
    """
    Convert frame-level detections into continuous regions.
    """

    regions = []

    current_start = None
    current_end = None

    for row in rows:

        detected = row[
            "low_frequency_voice"
        ]

        if detected:

            if current_start is None:

                current_start = row["start"]
                current_end = row["end"]

            else:

                gap = (
                    row["start"]
                    - current_end
                )

                if gap <= MERGE_GAP:

                    current_end = row["end"]

                else:

                    regions.append(
                        {
                            "start": current_start,
                            "end": current_end,
                            "duration": (
                                current_end
                                - current_start
                            ),
                        }
                    )

                    current_start = row["start"]
                    current_end = row["end"]

        else:

            if current_start is not None:

                regions.append(
                    {
                        "start": current_start,
                        "end": current_end,
                        "duration": (
                            current_end
                            - current_start
                        ),
                    }
                )

                current_start = None
                current_end = None

    if current_start is not None:

        regions.append(
            {
                "start": current_start,
                "end": current_end,
                "duration": (
                    current_end
                    - current_start
                ),
            }
        )

    # Remove very short detections.
    regions = [
        region
        for region in regions
        if region["duration"]
        >= MIN_SEGMENT_DURATION
    ]

    return regions


def save_regions(regions):
    """Save detected low-frequency regions as JSON."""

    import json

    data = {
        "total_regions": len(regions),
        "regions": regions,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
        )


def detect_low_frequency_voice():

    print("=" * 60)
    print("LOW-FREQUENCY VOICE DETECTION")
    print("=" * 60)

    rows = load_frequency_analysis()

    classified = classify_frames(rows)

    save_classified_frames(classified)

    regions = merge_regions(classified)

    save_regions(regions)

    voice_frames = sum(
        1
        for row in classified
        if row["voice_present"]
    )

    low_frequency_frames = sum(
        1
        for row in classified
        if row["low_frequency_voice"]
    )

    print()
    print(
        f"Total frames: {len(classified)}"
    )

    print(
        f"Voice frames: {voice_frames}"
    )

    print(
        f"Low-frequency voice frames: "
        f"{low_frequency_frames}"
    )

    print(
        f"Detected regions: {len(regions)}"
    )

    print()

    for index, region in enumerate(
        regions,
        start=1,
    ):

        print(
            f"{index:03d} | "
            f"{region['start']:.3f}s - "
            f"{region['end']:.3f}s | "
            f"{region['duration']:.3f}s"
        )

    print()
    print(
        f"Frame classification saved to:\n"
        f"{OUTPUT_CSV}"
    )

    print(
        f"Detected regions saved to:\n"
        f"{OUTPUT_JSON}"
    )

    print("=" * 60)


if __name__ == "__main__":
    detect_low_frequency_voice()