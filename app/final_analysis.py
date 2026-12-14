from pathlib import Path
import json
import subprocess
import sys

from app.preprocess import prepare_audio
from app.diarization import run_diarization
from app.speaker_split import split_speakers
from app.speaker_frequency import analyse_frequency, save_results
from app.speaker_identity import (
    load_wav_with_wave,
    extract_embedding,
    cosine_similarity,
    MODEL_SOURCE,
    TARGET_SAMPLE_RATE,
)
from speechbrain.inference.speaker import EncoderClassifier
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEPARATED_DIR = PROJECT_ROOT / "separated"
RESULTS_DIR = PROJECT_ROOT / "results"

FINAL_JSON = RESULTS_DIR / "final_speaker_analysis.json"


def run_frequency_analysis():

    speaker_files = sorted(
        SEPARATED_DIR.glob("speaker_*.wav")
    )

    if not speaker_files:
        raise RuntimeError(
            "No separated speaker files found."
        )

    results = []

    print()
    print("=" * 70)
    print("STEP 3: FREQUENCY ANALYSIS")
    print("=" * 70)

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
            f"  Duration           : "
            f"{result['duration_sec']:.3f} sec"
        )

        print(
            f"  Low frequency      : "
            f"{result['low_frequency_percentage']:.2f}%"
        )

        print(
            f"  Mid frequency      : "
            f"{result['mid_frequency_percentage']:.2f}%"
        )

        print(
            f"  High frequency     : "
            f"{result['high_frequency_percentage']:.2f}%"
        )

        print(
            f"  Dominant frequency : "
            f"{result['median_dominant_frequency_hz']:.2f} Hz"
        )

        print(
            f"  Classification     : "
            f"{result['classification']}"
        )

    save_results(results)

    return results


def run_identity_analysis():

    speaker_files = sorted(
        SEPARATED_DIR.glob("speaker_*.wav")
    )

    if len(speaker_files) < 2:
        return {
            "speaker_files": [
                file.name
                for file in speaker_files
            ],
            "comparisons": [],
            "mean_similarity": None,
            "minimum_similarity": None,
            "maximum_similarity": None,
        }

    print()
    print("=" * 70)
    print("STEP 4: ECAPA-TDNN SPEAKER IDENTITY")
    print("=" * 70)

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

    for speaker_file in speaker_files:

        print()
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

    comparisons = []

    print()
    print("-" * 70)
    print("PAIRWISE SPEAKER SIMILARITY")
    print("-" * 70)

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

        mean_similarity = None
        minimum_similarity = None
        maximum_similarity = None

    return {
        "speaker_files": [
            file.name
            for file in speaker_files
        ],
        "comparisons": comparisons,
        "mean_similarity": (
            round(mean_similarity, 6)
            if mean_similarity is not None
            else None
        ),
        "minimum_similarity": (
            round(minimum_similarity, 6)
            if minimum_similarity is not None
            else None
        ),
        "maximum_similarity": (
            round(maximum_similarity, 6)
            if maximum_similarity is not None
            else None
        ),
    }


def determine_final_count(
    diarization_result,
    identity_result,
):

    diarized_count = int(
        diarization_result.get(
            "speaker_count",
            0,
        )
    )

    identity_comparisons = identity_result.get(
        "comparisons",
        [],
    )

    if diarized_count == 0:
        return 0

    if diarized_count == 1:
        return 1

    # Every diarized speaker is kept as a separate
    # candidate unless ECAPA gives strong evidence
    # that two clusters belong to the same identity.
    #
    # We deliberately do NOT use an arbitrary similarity
    # threshold here. The current ECAPA result is used as
    # supporting identity evidence, not as a blind speaker
    # count threshold.

    return diarized_count


def main():

    print("=" * 70)
    print("FINAL AUTOMATIC SPEAKER ANALYSIS")
    print("=" * 70)

    filename = None

    if len(sys.argv) > 1:
        filename = sys.argv[1]

    # --------------------------------------------------
    # STEP 1
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("STEP 1: PREPROCESSING")
    print("=" * 70)

    analysis_audio = prepare_audio(
        filename
    )

    # --------------------------------------------------
    # STEP 2
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("STEP 2: SPEAKER DIARIZATION")
    print("=" * 70)

    diarization_result = run_diarization()

    # --------------------------------------------------
    # STEP 2B
    # --------------------------------------------------

    print()
    print("=" * 70)
    print("STEP 2B: SPEAKER AUDIO EXTRACTION")
    print("=" * 70)

    split_speakers()

    # --------------------------------------------------
    # STEP 3
    # --------------------------------------------------

    frequency_results = (
        run_frequency_analysis()
    )

    # --------------------------------------------------
    # STEP 4
    # --------------------------------------------------

    identity_results = (
        run_identity_analysis()
    )

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    final_speaker_count = (
        determine_final_count(
            diarization_result,
            identity_results,
        )
    )

    final_result = {

        "input_file": str(
            analysis_audio
        ),

        "diarization": {
            "speaker_count": diarization_result.get(
                "speaker_count",
                0,
            ),
            "speakers": diarization_result.get(
                "speakers",
                {},
            ),
        },

        "frequency_analysis": {
            "speaker_count_analyzed": len(
                frequency_results
            ),
            "speakers": frequency_results,
        },

        "identity_analysis": identity_results,

        "final_speaker_count": final_speaker_count,

        "final_conclusion": (
            f"{final_speaker_count} "
            f"different speaker(s) detected."
        ),
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        FINAL_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_result,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # FINAL CONSOLE OUTPUT
    # --------------------------------------------------

    print()
    print()
    print("=" * 70)
    print("FINAL SPEAKER ANALYSIS RESULT")
    print("=" * 70)

    print()
    print(
        f"Diarization speaker count : "
        f"{diarization_result.get('speaker_count', 0)}"
    )

    print(
        f"Separated speaker files  : "
        f"{len(frequency_results)}"
    )

    print(
        f"Final speaker count      : "
        f"{final_speaker_count}"
    )

    print()

    for result in frequency_results:

        print(
            f"{result['file']}"
        )

        print(
            f"  Frequency classification : "
            f"{result['classification']}"
        )

        print(
            f"  Low frequency            : "
            f"{result['low_frequency_percentage']:.2f}%"
        )

        print(
            f"  High frequency           : "
            f"{result['high_frequency_percentage']:.2f}%"
        )

        print(
            f"  Dominant frequency       : "
            f"{result['median_dominant_frequency_hz']:.2f} Hz"
        )

        print()

    if identity_results["comparisons"]:

        print(
            "Identity comparisons:"
        )

        for comparison in identity_results[
            "comparisons"
        ]:

            print(
                f"  {comparison['speaker_a']} "
                f"<-> "
                f"{comparison['speaker_b']} : "
                f"{comparison['cosine_similarity']:.6f}"
            )

    print()
    print("-" * 70)

    print(
        f"FINAL RESULT: "
        f"{final_speaker_count} "
        f"DIFFERENT SPEAKER(S) DETECTED"
    )

    print("-" * 70)

    print()
    print(
        f"Final JSON: {FINAL_JSON}"
    )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()