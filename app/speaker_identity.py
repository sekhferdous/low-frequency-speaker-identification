from pathlib import Path
import json
import wave

import numpy as np
import torch

from speechbrain.inference.speaker import EncoderClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEPARATED_DIR = PROJECT_ROOT / "separated"
RESULTS_DIR = PROJECT_ROOT / "results"

JSON_FILE = RESULTS_DIR / "speaker_identity_result.json"

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"

TARGET_SAMPLE_RATE = 16000


def load_wav_with_wave(path: Path):

    with wave.open(str(path), "rb") as wav:

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()

        raw = wav.readframes(frame_count)

    if sample_width != 2:

        raise ValueError(
            f"Expected 16-bit PCM WAV, "
            f"but got {sample_width * 8}-bit: {path}"
        )

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    ).astype(np.float32)

    if channels > 1:

        audio = audio.reshape(
            -1,
            channels,
        )

        audio = np.mean(
            audio,
            axis=1,
        )

    audio = audio / 32768.0

    waveform = torch.from_numpy(
        audio
    ).unsqueeze(0)

    return waveform, sample_rate


def resample_audio(
    waveform,
    original_rate,
    target_rate,
):

    if original_rate == target_rate:
        return waveform

    original_length = waveform.shape[-1]

    target_length = int(
        round(
            original_length
            * target_rate
            / original_rate
        )
    )

    waveform = torch.nn.functional.interpolate(
        waveform.unsqueeze(0),
        size=target_length,
        mode="linear",
        align_corners=False,
    ).squeeze(0)

    return waveform


def normalize_audio(waveform):

    peak = torch.max(
        torch.abs(waveform)
    )

    if peak > 0:

        waveform = (
            waveform / peak
        )

    return waveform


def extract_embedding(
    encoder,
    audio_path: Path,
):

    waveform, sample_rate = (
        load_wav_with_wave(
            audio_path
        )
    )

    waveform = resample_audio(
        waveform,
        sample_rate,
        TARGET_SAMPLE_RATE,
    )

    waveform = normalize_audio(
        waveform
    )

    with torch.no_grad():

        embedding = encoder.encode_batch(
            waveform
        )

    embedding = (
        embedding
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    return embedding


def cosine_similarity(a, b):

    a = np.asarray(
        a,
        dtype=np.float64,
    ).reshape(-1)

    b = np.asarray(
        b,
        dtype=np.float64,
    ).reshape(-1)

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:

        return 0.0

    return float(
        np.dot(a, b)
        / denominator
    )


def main():

    print("=" * 70)
    print(
        "ECAPA-TDNN SPEAKER IDENTITY VERIFICATION"
    )
    print("=" * 70)

    speaker_files = sorted(
        SEPARATED_DIR.glob(
            "speaker_*.wav"
        )
    )

    if len(speaker_files) < 2:

        raise RuntimeError(
            "At least two separated speaker files are required."
        )

    print()
    print(
        f"Separated speaker files: "
        f"{len(speaker_files)}"
    )

    print()
    print(
        "Loading ECAPA-TDNN model..."
    )

    encoder = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        run_opts={
            "device": "cpu"
        },
    )

    print(
        "ECAPA-TDNN model loaded."
    )

    embeddings = {}

    print()

    for speaker_file in speaker_files:

        print(
            f"Extracting embedding: "
            f"{speaker_file.name}"
        )

        embedding = extract_embedding(
            encoder,
            speaker_file,
        )

        embeddings[
            speaker_file.name
        ] = embedding

        print(
            f"  Embedding dimension: "
            f"{len(embedding)}"
        )

    print()
    print("-" * 70)
    print("PAIRWISE SPEAKER SIMILARITY")
    print("-" * 70)

    comparisons = []

    for i in range(
        len(speaker_files)
    ):

        for j in range(
            i + 1,
            len(speaker_files),
        ):

            file_a = speaker_files[i]
            file_b = speaker_files[j]

            similarity = cosine_similarity(
                embeddings[file_a.name],
                embeddings[file_b.name],
            )

            comparison = {
                "speaker_a": file_a.name,
                "speaker_b": file_b.name,
                "cosine_similarity": round(
                    similarity,
                    6,
                ),
            }

            comparisons.append(
                comparison
            )

            print()
            print(
                f"{file_a.name} "
                f"<-> "
                f"{file_b.name}"
            )

            print(
                f"  Cosine similarity: "
                f"{similarity:.6f}"
            )

    similarities = [
        item["cosine_similarity"]
        for item in comparisons
    ]

    if similarities:

        mean_similarity = float(
            np.mean(similarities)
        )

        minimum_similarity = float(
            np.min(similarities)
        )

        maximum_similarity = float(
            np.max(similarities)
        )

    else:

        mean_similarity = 0.0
        minimum_similarity = 0.0
        maximum_similarity = 0.0

    result = {

        "model": MODEL_SOURCE,

        "speaker_files": [
            file.name
            for file in speaker_files
        ],

        "speaker_file_count": len(
            speaker_files
        ),

        "comparisons": comparisons,

        "mean_similarity": round(
            mean_similarity,
            6,
        ),

        "minimum_similarity": round(
            minimum_similarity,
            6,
        ),

        "maximum_similarity": round(
            maximum_similarity,
            6,
        ),
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )

    print()
    print("=" * 70)
    print("IDENTITY VERIFICATION COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Speakers compared: "
        f"{len(speaker_files)}"
    )

    print(
        f"Mean similarity: "
        f"{mean_similarity:.6f}"
    )

    print(
        f"Minimum similarity: "
        f"{minimum_similarity:.6f}"
    )

    print(
        f"Maximum similarity: "
        f"{maximum_similarity:.6f}"
    )

    print()
    print(
        f"JSON: {JSON_FILE}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()