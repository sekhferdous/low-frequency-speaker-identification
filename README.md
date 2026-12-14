# Low Frequency Speaker Identification

A Python-based audio analysis project designed to detect low-frequency voice components, analyze speech segments, identify speakers, and perform speaker diarization.

## Features

- Audio preprocessing and conversion
- Low-frequency analysis (50–500 Hz)
- Voice frequency analysis (50–4000 Hz)
- Voice activity detection
- Speaker diarization
- Speaker separation
- Speaker frequency analysis
- Speaker identity comparison using ECAPA-TDNN embeddings
- JSON and CSV analysis reports

## Project Structure

\\\	ext
low-frequency-speaker-identification/
+-- app/
¦   +-- config.py
¦   +-- preprocess.py
¦   +-- frequency_detector.py
¦   +-- voice_detector.py
¦   +-- diarization.py
¦   +-- speaker_split.py
¦   +-- speaker_frequency.py
¦   +-- speaker_identity.py
¦   +-- final_analysis.py
¦   +-- run.py
+-- check_audio_levels.py
+-- check_separated.py
+-- requirements.txt
+-- .gitignore
+-- README.md
\\\

## Requirements

- Python 3.12 or compatible version
- FFmpeg
- PyTorch
- Torchaudio
- NumPy
- SciPy
- SoundFile
- Librosa
- Scikit-learn
- Pyannote Audio
- SpeechBrain

## Installation

Clone the repository:

\\\ash
git clone https://github.com/sekhferdous/low-frequency-speaker-identification.git
cd low-frequency-speaker-identification
\\\

Install dependencies:

\\\ash
python -m pip install -r requirements.txt
\\\

Install FFmpeg separately and make sure it is available in PATH.

## Usage

Place your audio file inside the input directory.

Run the analysis:

\\\ash
python -m app.final_analysis "your_audio_file.mp3"
\\\

The project generates analysis reports and speaker-related outputs in the configured project directories.

## Frequency Configuration

| Parameter | Frequency Range |
|---|---:|
| Low Frequency | 50–500 Hz |
| Voice Frequency | 50–4000 Hz |
| Sample Rate | 16000 Hz |
| Audio Channels | Mono |

## Technologies

- Python
- PyTorch
- Torchaudio
- Pyannote Audio
- SpeechBrain
- Librosa
- NumPy
- SciPy
- Scikit-learn

## Important Notes

- This project is under development.
- Speaker detection results depend on audio quality, overlapping speech, and model performance.
- Results should be validated against the original audio.
- Do not upload private audio recordings, generated audio files, API keys, or personal data.

## License

Add a suitable open-source license before distributing this project.
