
from pathlib import Path
import json
import os

import numpy as np
import torch
import soundfile as sf
from pyannote.audio import Pipeline

from app.config import CLEANED_DIR, RESULTS_DIR

INPUT_FILE = CLEANED_DIR / "analysis_audio.wav"
OUTPUT_JSON = RESULTS_DIR / "diarization_result.json"

MODEL_NAME = "pyannote/speaker-diarization-community-1"

# Automatic speaker-count range. No fixed speaker count.
MIN_SPEAKERS = 1
MAX_SPEAKERS = 10

def load_audio_as_memory(path: Path):
    waveform, sample_rate = sf.read(
        str(path),
        dtype="float32",
        always_2d=True,
    )

    # Convert stereo/multichannel audio to mono.
    if waveform.shape[1] > 1:
        waveform = np.mean(waveform, axis=1, keepdims=True)

    waveform = waveform.T.astype(np.float32)
    waveform = torch.from_numpy(waveform)

    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
    }

def load_diarization_pipeline():
    print("\nLoading pyannote speaker diarization model...\n")

    token = os.getenv("HF_TOKEN")

    if token:
        pipeline = Pipeline.from_pretrained(
            MODEL_NAME,
            token=token,
        )
    else:
        pipeline = Pipeline.from_pretrained(MODEL_NAME)

    if pipeline is None:
        raise RuntimeError("Could not load pyannote pipeline.")

    return pipeline

def get_annotation(output):
    if hasattr(output, "speaker_diarization"):
        return output.speaker_diarization

    if hasattr(output, "diarization"):
        return output.diarization

    if hasattr(output, "itertracks"):
        return output

    raise RuntimeError("Could not find diarization annotation.")

def detect_overlaps(speakers):
    all_segments = []

    for speaker, info in speakers.items():
        for segment in info["segments"]:
            all_segments.append({
                "speaker": speaker,
                "start": segment["start"],
                "end": segment["end"],
            })

    overlaps = []

    for i in range(len(all_segments)):
        for j in range(i + 1, len(all_segments)):
            first = all_segments[i]
            second = all_segments[j]

            if first["speaker"] == second["speaker"]:
                continue

            start = max(first["start"], second["start"])
            end = min(first["end"], second["end"])

            if end > start:
                overlaps.append({
                    "speaker_1": first["speaker"],
                    "speaker_2": second["speaker"],
                    "start": round(start, 4),
                    "end": round(end, 4),
                    "duration": round(end - start, 4),
                })

    return overlaps

def run_diarization():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input audio not found: {INPUT_FILE}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AUTOMATIC SPEAKER DIARIZATION")
    print("=" * 70)

    print(f"\nInput audio: {INPUT_FILE}")

    audio = load_audio_as_memory(INPUT_FILE)

    sample_rate = audio["sample_rate"]
    duration = audio["waveform"].shape[1] / sample_rate

    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {duration:.3f} seconds")
    print(f"Speaker search range: {MIN_SPEAKERS} to {MAX_SPEAKERS}")

    pipeline = load_diarization_pipeline()

    print("\nRunning diarization...")
    print("Please wait...\n")

    # Ask the model to estimate the count within a broad range.
    try:
        output = pipeline(
            audio,
            min_speakers=MIN_SPEAKERS,
            max_speakers=MAX_SPEAKERS,
        )
    except TypeError:
        print(
            "This pipeline version does not accept speaker-range "
            "arguments. Running automatic diarization instead."
        )
        output = pipeline(audio)

    annotation = get_annotation(output)

    speakers = {}

    for segment, _, speaker in annotation.itertracks(
        yield_label=True
    ):
        start = max(0.0, float(segment.start))
        end = min(duration, float(segment.end))

        # Ignore invalid or out-of-audio segments.
        if end <= start:
            continue

        speaker_name = str(speaker)

        if speaker_name not in speakers:
            speakers[speaker_name] = []

        speakers[speaker_name].append({
            "start": round(start, 4),
            "end": round(end, 4),
            "duration": round(end - start, 4),
        })

    speaker_names = sorted(speakers.keys())

    speaker_results = {}

    for speaker_name in speaker_names:
        segments = sorted(
            speakers[speaker_name],
            key=lambda item: item["start"],
        )

        total_duration = sum(
            item["duration"] for item in segments
        )

        speaker_results[speaker_name] = {
            "segment_count": len(segments),
            "total_duration": round(total_duration, 4),
            "segments": segments,
        }

    overlaps = detect_overlaps(speaker_results)

    result = {
        "input_file": str(INPUT_FILE),
        "sample_rate": sample_rate,
        "duration": round(duration, 4),
        "speaker_count": len(speaker_names),
        "speaker_count_range": {
            "minimum": MIN_SPEAKERS,
            "maximum": MAX_SPEAKERS,
        },
        "speakers": speaker_results,
        "overlap_count": len(overlaps),
        "overlaps": overlaps,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("DIARIZATION COMPLETE")
    print("=" * 70)

    print(f"\nDetected speakers: {len(speaker_names)}")

    for speaker_name in speaker_names:
        info = speaker_results[speaker_name]
        print(
            f"{speaker_name}: "
            f"{info['segment_count']} segments | "
            f"{info['total_duration']:.3f} seconds"
        )

    print(f"\nOverlapping segment pairs: {len(overlaps)}")
    for overlap in overlaps:
        print(
            f"{overlap['speaker_1']} <-> "
            f"{overlap['speaker_2']}: "
            f"{overlap['start']:.3f}s - "
            f"{overlap['end']:.3f}s"
        )

    print(f"\nResult saved to: {OUTPUT_JSON}")
    print("=" * 70)

    return result

if __name__ == "__main__":
    run_diarization()