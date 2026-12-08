"""Phone-level analyses: forced alignments mapped onto the 5 ms token grid of every clip.

results/phones/alignment_quality.csv   per language: aligned recordings, spoken-noise and minimum-length phones
results/phones/phone_durations.csv     per language: mean and median phone duration in the analysed window
results/<model>/boundary.csv           per clip and head: mean surprisal of predictions whose target lies in the
                                       same phone as the last context token, or in a new phone; by vowel/consonant
results/<model>/boundary_summary.csv   per language, head and category: gap vs English with bootstrap CI
results/<model>/peak.csv               per language: distance of the largest gap, in ms and in phones
results/<model>/vowel_onset.csv        per language: gap into a new vowel minus gap into a new consonant, 50 ms
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis import hier_boot
from config import (CLIP_S, CLIP_TOKENS, DATA, LANGUAGES, MODELS, N_HEADS, OTHER_LANGUAGES, RESULTS, SEED, SR,
                    TOKENS_PER_S, WARMUP_TOKENS)

SILENCE = {"", "sil", "sp", "spn", "<eps>"}
IPA_VOWELS = set("aeiouyæøœɑɒɐɔəɘɚɛɜɝɞɤɨɪʉʊʌʏɯɵɶ")
CATEGORIES = ["same", "new", "same_vowel", "same_consonant", "new_vowel", "new_consonant"]
SUMMARY_HEADS = (1, 5, 10, 13, 17, 20, 30, 40)
MIN_PHONE_S = 0.0301


def read_tier(path: Path, tier: str) -> list:
    text = path.read_text(encoding="utf-8")
    for block in re.split(r"item \[\d+\]:", text)[1:]:
        if re.search(rf'name = "{tier}"', block):
            iv = re.findall(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "(.*?)"', block, re.S)
            return [(float(a), float(b), c.strip()) for a, b, c in iv[1:]]
    return []


def is_vowel(label: str) -> bool:
    return bool(label) and label[0] in IPA_VOWELS


def token_phones(phones: list, offset_s: float) -> np.ndarray:
    idx = np.full(CLIP_TOKENS, -1, dtype=np.int32)
    centers = (np.arange(CLIP_TOKENS) + 0.5) / TOKENS_PER_S + offset_s
    for i, (a, b, label) in enumerate(phones):
        if label not in SILENCE:
            idx[(centers >= a) & (centers < b)] = i
    return idx


def alignments() -> dict:
    recs = pd.read_csv(DATA / "recordings.csv", dtype={"sentence_id": str})
    out = {}
    for r in recs.itertuples(index=False):
        tg = DATA / "alignments" / r.lang / f"{r.sentence_id}.TextGrid"
        if tg.exists():
            out[(r.lang, r.sentence_id)] = (read_tier(tg, "phones"), r.onset / SR, f"{r.lang}_{r.speaker}")
    return out


def describe(aligned: dict) -> None:
    out = RESULTS / "phones"
    out.mkdir(parents=True, exist_ok=True)
    recs = pd.read_csv(DATA / "recordings.csv", dtype={"sentence_id": str})
    quality, durations = [], []
    for lang in LANGUAGES:
        items = [v for (l, _), v in aligned.items() if l == lang]
        labels = [p for phones, _, _ in items for p in phones if p[2] not in ("", "sil", "<eps>")]
        n_spn = sum(p[2] == "spn" for p in labels)
        real = [p for p in labels if p[2] != "spn"]
        quality.append({"lang": lang, "recordings": int((recs.lang == lang).sum()), "aligned": len(items),
                        "spoken_noise_pct": 100 * n_spn / max(len(labels), 1),
                        "min_length_phone_pct": 100 * sum(b - a < MIN_PHONE_S for a, b, _ in real) / max(len(real), 1)})
        d = [1000 * (b - a) for phones, off, _ in items for a, b, lab in phones
             if lab not in SILENCE and a - off >= WARMUP_TOKENS / TOKENS_PER_S and b - off <= CLIP_S]
        durations.append({"lang": lang, "mean_ms": np.mean(d), "median_ms": np.median(d), "n_phones": len(d)})
    pd.DataFrame(quality).to_csv(out / "alignment_quality.csv", index=False)
    pd.DataFrame(durations).to_csv(out / "phone_durations.csv", index=False)


def boundary(model: str, aligned: dict) -> pd.DataFrame:
    surprisal = np.load(RESULTS / model / "surprisal.npz")
    rows = []
    for (lang, sid), (phones, offset, speaker) in aligned.items():
        M = surprisal[f"{lang}/{sid}"].astype(np.float32)
        pidx = token_phones(phones, offset)
        vowel = np.array([is_vowel(p[2]) for p in phones] + [False])
        for k in range(1, N_HEADS + 1):
            j = np.arange(max(WARMUP_TOKENS, k), CLIP_TOKENS)
            tgt, ctx, s = pidx[j], pidx[j - k], M[j, k - 1]
            ok = (tgt >= 0) & (ctx >= 0)
            same, new, v = ok & (tgt == ctx), ok & (tgt != ctx), vowel[tgt]
            masks = {"same": same, "new": new, "same_vowel": same & v, "same_consonant": same & ~v,
                     "new_vowel": new & v, "new_consonant": new & ~v}
            rows.append({"lang": lang, "sentence_id": sid, "speaker": speaker, "head": k,
                         **{c: float(np.nanmean(s[m])) if m.any() else np.nan for c, m in masks.items()}})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / model / "boundary.csv", index=False)
    return out


def paired(b: pd.DataFrame, lang: str, head: int) -> pd.DataFrame:
    g = b[(b.lang == lang) & (b["head"] == head)].set_index("sentence_id")
    en = b[(b.lang == "en_us") & (b["head"] == head)].set_index("sentence_id")[CATEGORIES]
    g = g.join(en, rsuffix="_en", how="inner")
    for c in CATEGORIES:
        g[f"gap_{c}"] = g[c] - g[f"{c}_en"]
    return g


def summarise(model: str, b: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for lang in OTHER_LANGUAGES:
        for h in SUMMARY_HEADS:
            g = paired(b, lang, h)
            for c in CATEGORIES:
                est, lo, hi, ns = hier_boot(g[f"gap_{c}"], g["speaker"], rng)
                rows.append({"lang": lang, "head": h, "ms": 5 * h, "category": c, "gap": est, "ci_lo": lo,
                             "ci_hi": hi, "n_speakers": ns})
    pd.DataFrame(rows).to_csv(RESULTS / model / "boundary_summary.csv", index=False)

    vo = []
    for lang in OTHER_LANGUAGES:
        g = paired(b, lang, 10)
        est, lo, hi, ns = hier_boot(g["gap_new_vowel"] - g["gap_new_consonant"], g["speaker"], rng)
        vo.append({"lang": lang, "pitch": LANGUAGES[lang][2], "extra_gap": est, "ci_lo": lo, "ci_hi": hi,
                   "n_speakers": ns})
    pd.DataFrame(vo).to_csv(RESULTS / model / "vowel_onset.csv", index=False)

    gap = pd.read_csv(RESULTS / model / "gap_vs_english.csv")
    dur = pd.read_csv(RESULTS / "phones" / "phone_durations.csv").set_index("lang")["mean_ms"]
    pk = []
    for lang, g in gap.groupby("lang"):
        r = g.loc[g["gap"].idxmax()]
        pk.append({"lang": lang, "peak_ms": r["ms"], "peak_gap": r["gap"], "phone_ms": dur[lang],
                   "peak_in_phones": r["ms"] / dur[lang], "peak_in_english_phones": r["ms"] / dur["en_us"]})
    pk = pd.DataFrame(pk)
    pk.to_csv(RESULTS / model / "peak.csv", index=False)
    rho, p = spearmanr(pk["peak_ms"], pk["phone_ms"])
    pd.DataFrame([{"spearman_rho": rho, "p": p, "n_languages": len(pk),
                   "mean_peak_in_phones": pk.peak_in_phones.mean(), "min_peak_in_phones": pk.peak_in_phones.min(),
                   "max_peak_in_phones": pk.peak_in_phones.max()}]).to_csv(RESULTS / model / "peak_stats.csv",
                                                                            index=False)
    print(f"{model}: peak vs phone duration rho = {rho:+.2f} (p = {p:.2f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    args = ap.parse_args()
    aligned = alignments()
    describe(aligned)
    for model in args.models:
        summarise(model, boundary(model, aligned))


if __name__ == "__main__":
    main()
