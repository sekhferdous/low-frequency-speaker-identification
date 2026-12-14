from pathlib import Path
import wave
import numpy as np


for path in sorted(
    Path("separated").glob("speaker_*.wav")
):
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    )

    duration = frames / sample_rate

    print(
        f"{path.name}: "
        f"duration={duration:.3f}s, "
        f"max={np.max(np.abs(audio))}, "
        f"nonzero={np.count_nonzero(audio)}, "
        f"samples={len(audio)}"
    )