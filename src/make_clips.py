"""Cut 5.5 s clips from speech onset and build the pitch conditions.

Natural clips: data/clips/<lang>/<sentence_id>.wav for every recording.
Pitch conditions (English and Mandarin): WORLD resynthesis with the original F0 (<lang>_resynth)
and with voiced F0 held at the utterance's mean log-F0 (<lang>_flat).
Writes data/clips.csv (condition, sentence_id, lang).
"""
import numpy as np
import pandas as pd
import pyworld as pw
from tqdm import tqdm

from audio import crop, normalise, read_wav, write_wav
from config import DATA, PITCH_LANGUAGES, SR


def world(x: np.ndarray, flat: bool) -> np.ndarray:
    xd = x.astype(np.float64)
    f0, t = pw.harvest(xd, SR, frame_period=5.0)
    sp = pw.cheaptrick(xd, f0, t, SR)
    ap = pw.d4c(xd, f0, t, SR)
    voiced = f0 > 0
    if flat and voiced.any():
        f0 = np.where(voiced, np.exp(np.mean(np.log(f0[voiced]))), 0.0)
    y = pw.synthesize(f0, sp, ap, SR, frame_period=5.0)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


def main() -> None:
    recs = pd.read_csv(DATA / "recordings.csv", dtype={"sentence_id": str})
    rows = []
    for r in tqdm(recs.itertuples(index=False), total=len(recs), desc="clips"):
        x = normalise(crop(read_wav(DATA / "raw" / r.lang / f"{r.sentence_id}.wav"), int(r.onset)))
        write_wav(DATA / "clips" / r.lang / f"{r.sentence_id}.wav", x)
        rows.append((r.lang, r.sentence_id, r.lang))
        if r.lang in PITCH_LANGUAGES:
            for cond, flat in (("resynth", False), ("flat", True)):
                write_wav(DATA / "clips" / f"{r.lang}_{cond}" / f"{r.sentence_id}.wav", normalise(world(x, flat)))
                rows.append((f"{r.lang}_{cond}", r.sentence_id, r.lang))
    pd.DataFrame(rows, columns=["condition", "sentence_id", "lang"]).to_csv(DATA / "clips.csv", index=False)
    print(f"{len(rows)} clips -> {DATA / 'clips'}")


if __name__ == "__main__":
    main()
