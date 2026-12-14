from pathlib import Path
import json

import numpy as np
import torch
import soundfile as sf

from pyannote.audio import Pipeline

from app.config import CLEANED_DIR, RESULTS_DIR


INPUT_FILE = CLEANED_DIR / "analysis_audio.wav"
OUTPUT_JSON = RESULTS_DIR / "diarization_result.json"

# যদি Hugging Face token environment variable হিসেবে সেট করা থাকে,
# নিচের command দিয়ে পরে সেট করা যাবে।
HF_TOKEN = None


def load_audio_as_memory(path: Path):
    """
    WAV audio-কে memory-তে load করা হয়।
    ফলে pyannote-এর torchcodec audio decoder ব্যবহার করতে হয় না।
    """

    waveform, sample_rate = sf.read(
        str(path),
        dtype="float32",
        always_2d=True,
    )

    # soundfile:
    # samples x channels
    #
    # PyTorch/pyannote:
    # channels x samples
    waveform = waveform.T

    waveform = np.asarray(
        waveform,
        dtype=np.float32,
    )

    waveform = torch.from_numpy(waveform)

    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
    }


def load_diarization_pipeline():
    print()
    print("Loading pyannote speaker diarization model...")
    print()

    model_name = "pyannote/speaker-diarization-community-1"

    if HF_TOKEN:
        pipeline = Pipeline.from_pretrained(
            model_name,
            token=HF_TOKEN,
        )
    else:
        pipeline = Pipeline.from_pretrained(
            model_name,
        )

    if pipeline is None:
        raise RuntimeError(
            "Could not load pyannote speaker diarization pipeline."
        )

    return pipeline


def get_annotation(output):
    """
    pyannote-এর বিভিন্ন API output format handle করে।

    নতুন pyannote:
        DiarizeOutput

    পুরোনো pyannote:
        Annotation
    """

    # New pyannote API
    if hasattr(output, "speaker_diarization"):
        return output.speaker_diarization

    # কিছু version-এ diarization নামে থাকতে পারে
    if hasattr(output, "diarization"):
        return output.diarization

    # Old API
    if hasattr(output, "itertracks"):
        return output

    raise RuntimeError(
        "Could not find speaker diarization annotation "
        "inside pyannote output."
    )


def run_diarization():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input audio not found:\n{INPUT_FILE}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("SPEAKER DIARIZATION")
    print("=" * 70)

    print()
    print(f"Input audio: {INPUT_FILE}")

    audio = load_audio_as_memory(INPUT_FILE)

    duration = (
        audio["waveform"].shape[1]
        / audio["sample_rate"]
    )

    print(
        f"Sample rate: "
        f"{audio['sample_rate']} Hz"
    )

    print(
        f"Duration: "
        f"{duration:.3f} seconds"
    )

    pipeline = load_diarization_pipeline()

    print()
    print("Running speaker diarization...")
    print("Please wait...")
    print()

    output = pipeline(audio)

    annotation = get_annotation(output)

    speakers = {}

    for segment, _, speaker in annotation.itertracks(
        yield_label=True
    ):
        speaker_name = str(speaker)

        if speaker_name not in speakers:
            speakers[speaker_name] = []

        speakers[speaker_name].append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "duration": float(
                    segment.end - segment.start
                ),
            }
        )

    speaker_names = sorted(
        speakers.keys()
    )

    result = {
        "input_file": str(INPUT_FILE),
        "sample_rate": audio["sample_rate"],
        "duration": duration,
        "speaker_count": len(speaker_names),
        "speakers": {},
    }

    for speaker_name in speaker_names:

        segments = speakers[speaker_name]

        total_duration = sum(
            segment["duration"]
            for segment in segments
        )

        result["speakers"][speaker_name] = {
            "segment_count": len(segments),
            "total_duration": total_duration,
            "segments": segments,
        }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
        )

    print("=" * 70)
    print("DIARIZATION COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Detected speakers: "
        f"{len(speaker_names)}"
    )

    print()

    for speaker_name in speaker_names:

        information = result[
            "speakers"
        ][speaker_name]

        print(
            f"{speaker_name}: "
            f"{information['segment_count']} segments | "
            f"{information['total_duration']:.3f} seconds"
        )

    print()

    print(
        f"Result saved to:"
    )

    print(OUTPUT_JSON)

    print()
    print("=" * 70)

    return result


if __name__ == "__main__":
    run_diarization()