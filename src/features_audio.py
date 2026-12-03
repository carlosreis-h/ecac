"""Section 10.1 — engineered audio features.

Every function here is **stateless**: it reads one file and returns numbers.
Nothing is fitted on the corpus, so these can be computed once for every song,
test songs included, without leaking anything (Lecture 8, rule 4).

Groups covered (the brief asks for 4 of 8):
  dynamics     — RMS over frames
  tone colour  — spectral centroid, rolloff, flatness, MFCC
  rhythm       — onset rate, tempo
  harmony      — chroma
  melody       — f0 statistics

The extractor resamples to 22 050 Hz mono and uses a 2048-sample window with a
512-sample hop (librosa defaults, Lecture 8 slide 11).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 22_050
N_FFT = 2048
HOP = 512
N_MFCC = 13

# One row of documentation per feature group (Section 10.1 requires this).
DOCUMENTATION = [
    ("dynamics", "rms_mean, rms_std", "RMS of each frame, then mean and SD over the song", "arousal"),
    ("dynamics", "rms_p90", "90th percentile of the frame RMS: the loud passages", "arousal"),
    ("tone colour", "centroid_mean, centroid_std", "spectral centroid per frame, mean and SD", "arousal"),
    ("tone colour", "rolloff_mean", "frequency below which 95% of the power lies", "arousal"),
    ("tone colour", "flatness_mean", "spectral flatness: noise-like against tonal", "valence"),
    ("tone colour", "mfcc_01_mean .. mfcc_13_mean", "13 mel-frequency cepstral coefficients, mean over frames", "both"),
    ("tone colour", "mfcc_02_std .. mfcc_13_std", "the same coefficients, SD over frames", "both"),
    ("rhythm", "onset_rate", "onsets detected per second", "arousal"),
    ("rhythm", "tempo_bpm", "estimated tempo in beats per minute", "arousal"),
    ("harmony", "chroma_std", "SD of the 12 pitch-class energies: tonal variety", "both"),
    ("harmony", "chroma_entropy", "entropy of the pitch-class distribution", "both"),
    ("melody", "f0_mean, f0_std", "fundamental frequency statistics (pyin), in Hz", "arousal"),
    ("melody", "f0_range", "difference between the 95th and 5th percentile of f0", "arousal"),
]


def _empty() -> dict:
    """The same keys for every song, all NaN, when the file is missing or unreadable."""
    # A list, not a set: the column order must be the same in every run and in the app.
    keys = ["rms_mean", "rms_std", "rms_p90", "centroid_mean", "centroid_std",
            "rolloff_mean", "flatness_mean", "onset_rate", "tempo_bpm",
            "chroma_std", "chroma_entropy", "f0_mean", "f0_std", "f0_range"]
    keys += [f"mfcc_{i:02d}_mean" for i in range(1, N_MFCC + 1)]
    keys += [f"mfcc_{i:02d}_std" for i in range(2, N_MFCC + 1)]
    return {key: float("nan") for key in keys}


def audio_features(path) -> dict:
    """Read one audio file and return the feature dictionary."""
    if path is None:
        return _empty()
    path = Path(path)
    if not path.is_file():
        return _empty()
    try:
        import librosa

        y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        if y.size == 0:
            return _empty()

        out = _empty()
        stft = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
        if stft.size == 0:
            return _empty()

        rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
        out["rms_mean"] = float(np.mean(rms))
        out["rms_std"] = float(np.std(rms))
        out["rms_p90"] = float(np.percentile(rms, 90))

        centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
        out["centroid_mean"] = float(np.mean(centroid))
        out["centroid_std"] = float(np.std(centroid))

        rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr, roll_percent=0.95)[0]
        out["rolloff_mean"] = float(np.mean(rolloff))

        flatness = librosa.feature.spectral_flatness(S=stft)[0]
        out["flatness_mean"] = float(np.mean(flatness))

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
        for i in range(N_MFCC):
            out[f"mfcc_{i + 1:02d}_mean"] = float(np.mean(mfcc[i]))
            if i >= 1:
                out[f"mfcc_{i + 1:02d}_std"] = float(np.std(mfcc[i]))

        onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP, backtrack=False)
        out["onset_rate"] = float(len(onsets) / (len(y) / sr))

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
        out["tempo_bpm"] = float(np.atleast_1d(tempo)[0])

        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        profile = chroma.mean(axis=1)
        out["chroma_std"] = float(np.std(profile))
        total = profile.sum()
        if total > 0:
            p = profile / total
            p = p[p > 0]
            out["chroma_entropy"] = float(-(p * np.log(p)).sum())

        f0, voiced, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr
        )
        f0v = f0[np.isfinite(f0)]
        if f0v.size:
            out["f0_mean"] = float(np.mean(f0v))
            out["f0_std"] = float(np.std(f0v))
            out["f0_range"] = float(np.percentile(f0v, 95) - np.percentile(f0v, 5))

        return out
    except Exception:
        return _empty()


def feature_names() -> list[str]:
    return list(_empty().keys())
