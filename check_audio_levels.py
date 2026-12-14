from pathlib import Path
import wave
import numpy as np


FILES = [
    Path("cleaned/analysis_audio.wav"),
    Path("separated/speaker_01.wav"),
    Path("separated/speaker_02.wav"),
]


for path in FILES:

    with wave.open(str(path), "rb") as wav:

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()

        raw = wav.readframes(frames)

    audio = np.frombuffer(
        raw,
        dtype=np.int16,
    ).astype(np.float32)

    peak = float(np.max(np.abs(audio)))

    rms = float(
        np.sqrt(
            np.mean(audio ** 2)
        )
    )

    duration = frames / sample_rate

    if rms > 0:
        rms_db = 20 * np.log10(
            rms / 32768.0
        )
    else:
        rms_db = -120.0

    print("=" * 60)
    print(f"FILE       : {path}")
    print(f"DURATION   : {duration:.3f} sec")
    print(f"SAMPLE RATE: {sample_rate} Hz")
    print(f"CHANNELS   : {channels}")
    print(f"PEAK       : {peak:.2f}")
    print(f"RMS        : {rms:.2f}")
    print(f"RMS dBFS   : {rms_db:.2f} dB")