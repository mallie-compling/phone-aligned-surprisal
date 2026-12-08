# Phone-aligned surprisal of an English-trained speech model

Surprisal of the pretrained AuriStream 1B model (LibriLight) on the same FLEURS sentences read in English and
14 other languages, mapped onto Montreal Forced Aligner phone alignments.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
conda env create -f environment-mfa.yml                  # Montreal Forced Aligner
```

## Run

```bash
./run_all.sh
```

| Step | Script | Output |
|---|---|---|
| 1 | `src/fetch_fleurs.py` | `data/raw/`, `data/recordings.csv` |
| 2 | `src/make_clips.py` | `data/clips/`, `data/clips.csv` |
| 3 | `src/align.py` (MFA environment) | `data/alignments/` |
| 4 | `src/surprisal.py --model trained / random` | `results/<model>/surprisal.npz` |
| 5 | `src/analysis.py` | `results/<model>/clip_means.csv`, `gap_vs_english.csv`, `mixed_model.csv`, `pitch.csv` |
| 6 | `src/phones.py` | `results/phones/`, `results/<model>/boundary_summary.csv`, `peak.csv`, `vowel_onset.csv` |
| 7 | `src/figures.py` | `figures/` |

`data/manifest.csv` lists the FLEURS recording used for every language and sentence, with its estimated speaker
and speech onset. FLEURS, the model, the tokenizer and the MFA models are pinned to fixed revisions in
`src/config.py`.
