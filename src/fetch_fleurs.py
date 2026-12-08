"""Download the FLEURS recordings listed in data/manifest.csv.

Writes data/raw/<lang>/<sentence_id>.wav and data/recordings.csv
(transcription, speech onset and noise floor of every recording).
"""
import csv
import io
import tarfile

import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from audio import noise_floor_db, speech_onset, write_wav
from config import DATA, FLEURS_REPO, FLEURS_REVISION, LANGUAGES, MANIFEST, SR

TSV_COLUMNS = ["sentence_id", "file_name", "raw_transcription", "transcription", "phonemes", "num_samples",
               "gender"]


def hub_file(path: str) -> str:
    return hf_hub_download(FLEURS_REPO, path, repo_type="dataset", revision=FLEURS_REVISION)


def transcripts(lang: str, split: str) -> dict:
    df = pd.read_csv(hub_file(f"data/{lang}/{split}.tsv"), sep="\t", header=None, quoting=csv.QUOTE_NONE,
                     dtype=str, keep_default_na=False).iloc[:, :len(TSV_COLUMNS)]
    df.columns = TSV_COLUMNS[:df.shape[1]]
    return dict(zip(df["file_name"], df["raw_transcription"]))


def decode(raw: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


def main() -> None:
    manifest = pd.read_csv(MANIFEST, dtype={"sentence_id": str})
    rows = []
    for (lang, split), group in manifest.groupby(["lang", "split"], sort=False):
        if lang not in LANGUAGES:
            continue
        wanted = {r.file_name: r for r in group.itertuples(index=False)}
        text = transcripts(lang, split)
        with tarfile.open(hub_file(f"data/{lang}/audio/{split}.tar.gz"), "r:gz") as tar:
            for member in tqdm(tar, desc=f"{lang}/{split}", leave=False):
                r = wanted.get(member.name.rsplit("/", 1)[-1])
                if r is None:
                    continue
                x = decode(tar.extractfile(member).read())
                onset = speech_onset(x)
                if onset != r.onset:
                    raise RuntimeError(f"{lang}/{r.sentence_id}: onset {onset} differs from manifest {r.onset}")
                write_wav(DATA / "raw" / lang / f"{r.sentence_id}.wav", x)
                rows.append({"lang": lang, "sentence_id": r.sentence_id, "speaker": r.speaker, "onset": onset,
                             "floor_db": noise_floor_db(x), "transcription": text[r.file_name]})
        print(f"{lang}/{split}: {sum(1 for x in rows if x['lang'] == lang)} recordings")
    out = pd.DataFrame(rows)
    missing = len(manifest) - len(out)
    if missing:
        raise RuntimeError(f"{missing} manifest recordings were not found")
    out.to_csv(DATA / "recordings.csv", index=False)
    print(f"{len(out)} recordings -> {DATA / 'recordings.csv'}")


if __name__ == "__main__":
    main()
