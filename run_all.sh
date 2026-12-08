#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/src"

python fetch_fleurs.py
python make_clips.py
conda run -n mfa --no-capture-output python align.py
python surprisal.py --model trained
python surprisal.py --model random
python analysis.py
python phones.py
python figures.py
