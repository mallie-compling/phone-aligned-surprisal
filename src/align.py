"""Phone-level forced alignment of every recording with the Montreal Forced Aligner.

Run inside the MFA environment (environment-mfa.yml). Downloads the pinned pretrained models to
models/mfa/, builds one corpus per language (recording + transcription) and writes TextGrids to
data/alignments/<lang>/.
"""
import argparse
import csv
import shutil
import subprocess
import urllib.request
from pathlib import Path

from config import DATA, LANGUAGES, MFA_EXTRA_FLAGS, MFA_MODELS, MFA_RELEASES, ROOT

MODEL_DIR = ROOT / "models" / "mfa"
SUFFIX = {"acoustic": "zip", "dictionary": "dict", "g2p": "zip"}


def fetch_model(kind: str, name: str, version: str) -> Path:
    path = MODEL_DIR / kind / f"{name}_{version}.{SUFFIX[kind]}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{MFA_RELEASES}/{kind}-{name}-{version}/{name}.{SUFFIX[kind]}"
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh)
        tmp.rename(path)
    return path


def build_corpus(lang: str, recordings: list) -> Path:
    corpus = DATA / "mfa_corpus" / lang
    corpus.mkdir(parents=True, exist_ok=True)
    for r in recordings:
        wav = corpus / f"{r['sentence_id']}.wav"
        if not wav.exists():
            shutil.copy(DATA / "raw" / lang / f"{r['sentence_id']}.wav", wav)
        (corpus / f"{r['sentence_id']}.lab").write_text(r["transcription"].strip(), encoding="utf-8")
    return corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(LANGUAGES))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    with open(DATA / "recordings.csv", encoding="utf-8") as fh:
        recordings = list(csv.DictReader(fh))
    for lang in args.langs:
        acoustic, dictionary, g2p = MFA_MODELS[lang]
        out = DATA / "alignments" / lang
        cmd = ["mfa", "align", "--clean", "-j", str(args.jobs),
               str(build_corpus(lang, [r for r in recordings if r["lang"] == lang])),
               str(fetch_model("dictionary", *dictionary)), str(fetch_model("acoustic", *acoustic)), str(out)]
        if g2p:
            cmd += ["--g2p_model_path", str(fetch_model("g2p", *g2p))]
        cmd += MFA_EXTRA_FLAGS.get(lang, [])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(f"{lang}: {len(list(out.glob('*.TextGrid')))} TextGrids")


if __name__ == "__main__":
    main()
