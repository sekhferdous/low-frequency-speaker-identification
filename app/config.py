from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# DATA DIRECTORIES
# ============================================================

INPUT_DIR = PROJECT_ROOT / "input"

CLEANED_DIR = PROJECT_ROOT / "cleaned"

DETECTED_DIR = PROJECT_ROOT / "detected"

RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# AUDIO SETTINGS
# ============================================================

# Target sample rate used for analysis.
SAMPLE_RATE = 16000

# Convert audio to mono.
CHANNELS = 1


# ============================================================
# FRAME SETTINGS
# ============================================================

# Analysis frame length in milliseconds.
FRAME_MS = 25

# Frame hop in milliseconds.
HOP_MS = 10


# ============================================================
# FREQUENCY ANALYSIS
# ============================================================

# Frequency range that we will analyse as the low-frequency
# region.
#
# IMPORTANT:
# This is an initial analysis range.
# We will tune it after testing with your real audio.
#
LOW_FREQ_MIN = 50
LOW_FREQ_MAX = 500


# Human voice analysis range.
VOICE_FREQ_MIN = 50
VOICE_FREQ_MAX = 4000


# ============================================================
# LOW-FREQUENCY ENERGY THRESHOLDS
# ============================================================

# Minimum ratio of low-frequency energy compared with
# total voice-band energy.
#
# This is NOT the final value.
# We will tune it after seeing your real recordings.
LOW_FREQ_RATIO_THRESHOLD = 0.45


# Minimum total energy required before considering a frame
# as possible voice.
ENERGY_THRESHOLD_DB = -45.0


# ============================================================
# SEGMENT SETTINGS
# ============================================================

# Minimum duration of a detected low-frequency region.
MIN_SEGMENT_DURATION = 0.20

# Merge nearby detected regions when the gap is smaller
# than this value.
MERGE_GAP = 0.15


# ============================================================
# OUTPUT SETTINGS
# ============================================================

DETECTED_AUDIO_FILENAME = "low_frequency_detected.wav"

RESULT_JSON_FILENAME = "low_frequency_detection.json"

ANALYSIS_CSV_FILENAME = "frequency_analysis.csv"


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

for directory in [
    INPUT_DIR,
    CLEANED_DIR,
    DETECTED_DIR,
    RESULTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)