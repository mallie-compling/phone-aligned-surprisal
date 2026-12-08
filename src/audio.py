from pathlib import Path

import numpy as np
import soundfile as sf

from config import (CLIP_S, HOP, NOISE_FLOOR_PERCENTILE, ONSET_RUN, PREROLL_S, SPEECH_MARGIN_DB,
                    SPEECH_RANGE_DB, SR, TARGET_RMS)

WINDOW = 400


def read_wav(path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


def write_wav(path, x: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), SR, subtype="PCM_16")


def frame_db(x: np.ndarray) -> np.ndarray:
    """Level (dB) of a 25 ms window ending at each 5 ms step, aligned with the model's token grid."""
    n = len(x) // HOP
    padded = np.concatenate([np.zeros(WINDOW, dtype=x.dtype), x])
    ends = (np.arange(n) + 1) * HOP + WINDOW
    csum = np.concatenate([[0.0], np.cumsum(padded.astype(np.float64) ** 2)])
    energy = (csum[ends] - csum[ends - WINDOW]) / WINDOW
    return 10 * np.log10(energy + 1e-12)


def noise_floor_db(x: np.ndarray) -> float:
    return float(np.percentile(frame_db(x), NOISE_FLOOR_PERCENTILE))


def speech_onset(x: np.ndarray) -> int | None:
    """Sample index where sustained speech begins (minus a short pre-roll); None if there is none."""
    db = frame_db(x)
    floor, peak = np.percentile(db, NOISE_FLOOR_PERCENTILE), db.max()
    active = (db > floor + SPEECH_MARGIN_DB) & (db > peak - SPEECH_RANGE_DB)
    k, w = ONSET_RUN
    runs = np.flatnonzero(np.convolve(active.astype(int), np.ones(w, int), mode="valid") >= k)
    if not runs.size:
        return None
    return int(max(0, (runs[0] + 1) * HOP - WINDOW - int((PREROLL_S - 0.025) * SR)))


def crop(x: np.ndarray, onset: int) -> np.ndarray:
    return x[onset:onset + int(round(CLIP_S * SR))]


def normalise(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    x = x * (TARGET_RMS / (np.sqrt(np.mean(x ** 2)) + 1e-9))
    peak = np.abs(x).max()
    return x * (0.99 / peak) if peak > 0.99 else x


def speech_mask(segment: np.ndarray, floor_db: float, n_tokens: int) -> np.ndarray:
    """Token-level speech mask: above the recording's noise floor and within range of the clip's peak."""
    db = frame_db(segment)
    db = np.pad(db, (0, max(0, n_tokens - len(db))), constant_values=-120.0)[:n_tokens]
    return (db > db.max() - SPEECH_RANGE_DB) & (db > floor_db + SPEECH_MARGIN_DB)
