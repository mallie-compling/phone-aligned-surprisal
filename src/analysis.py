"""Clip-level analyses of results/<model>/surprisal.npz.

clip_means.csv      mean surprisal per clip and head over speech tokens after the first second
gap_vs_english.csv  per language and head: speaker-weighted mean of (language - English, same sentence)
                    with a two-level bootstrap CI (speakers, then sentences within speaker)
mixed_model.csv     surprisal ~ language + (1|speaker) + (1|sentence) at 5 ms and 200 ms
pitch.csv           flat minus resynthesised pitch condition, English and Mandarin
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from audio import crop, read_wav, speech_mask
from config import (DATA, LANGUAGES, MIN_CLIPS_PER_SPEAKER, MODELS, N_BOOT, N_HEADS, OTHER_LANGUAGES,
                    PITCH_LANGUAGES, RESULTS, SEED, WARMUP_TOKENS)

HEADS = [f"head_{k}" for k in range(1, N_HEADS + 1)]


def hier_boot(values, speakers, rng, n=N_BOOT):
    """Speaker-weighted mean and 95% CI from a two-level bootstrap (speakers, then items within speaker)."""
    df = pd.DataFrame({"v": np.asarray(values, float), "s": np.asarray(speakers)}).dropna()
    groups = [g["v"].to_numpy() for _, g in df.groupby("s") if len(g) >= MIN_CLIPS_PER_SPEAKER]
    if not groups:
        return np.nan, np.nan, np.nan, 0
    est = float(np.mean([g.mean() for g in groups]))
    within = np.stack([g[rng.integers(0, len(g), size=(n, len(g)))].mean(axis=1) for g in groups])
    pick = rng.integers(0, len(groups), size=(n, len(groups)))
    boot = within[pick, np.arange(n)[:, None]].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi), len(groups)


def clip_means(model: str) -> pd.DataFrame:
    surprisal = np.load(RESULTS / model / "surprisal.npz")
    recs = pd.read_csv(DATA / "recordings.csv", dtype={"sentence_id": str}).set_index(["lang", "sentence_id"])
    clips = pd.read_csv(DATA / "clips.csv", dtype={"sentence_id": str})
    masks, rows = {}, []
    for r in clips.itertuples(index=False):
        M = surprisal[f"{r.condition}/{r.sentence_id}"].astype(np.float32)
        key = (r.lang, r.sentence_id)
        if key not in masks:
            rec = recs.loc[key]
            segment = crop(read_wav(DATA / "raw" / r.lang / f"{r.sentence_id}.wav"), int(rec.onset))
            mask = speech_mask(segment, float(rec.floor_db), M.shape[0])
            mask[:WARMUP_TOKENS] = False
            masks[key] = mask
        means = np.nanmean(M[masks[key]], axis=0)
        rows.append({"condition": r.condition, "sentence_id": r.sentence_id, "lang": r.lang,
                     "speaker": f"{r.lang}_{recs.loc[key, 'speaker']}", **dict(zip(HEADS, means))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / model / "clip_means.csv", index=False)
    return out


def gaps(cm: pd.DataFrame, rng) -> pd.DataFrame:
    nat = cm[cm.condition.isin(LANGUAGES)]
    en = nat[nat.condition == "en_us"].set_index("sentence_id")
    rows = []
    for lang in OTHER_LANGUAGES:
        g = nat[nat.condition == lang].set_index("sentence_id").join(en[HEADS], rsuffix="_en", how="inner")
        for k, h in enumerate(HEADS, start=1):
            est, lo, hi, ns = hier_boot(g[h] - g[f"{h}_en"], g["speaker"], rng)
            rows.append({"lang": lang, "head": k, "ms": 5 * k, "gap": est, "ci_lo": lo, "ci_hi": hi,
                         "n_speakers": ns, "n_sentences": len(g)})
    return pd.DataFrame(rows)


def mixed_models(cm: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf
    nat = cm[cm.condition.isin(LANGUAGES)]
    rows = []
    for k in (1, N_HEADS):
        d = nat[["condition", "speaker", "sentence_id", f"head_{k}"]].rename(columns={f"head_{k}": "y"}).dropna()
        d["one"] = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("y ~ C(condition, Treatment('en_us'))", d, groups="one", re_formula="0",
                              vc_formula={"speaker": "0 + C(speaker)", "sentence": "0 + C(sentence_id)"}
                              ).fit(reml=True)
        conf = fit.conf_int()
        for name in fit.fe_params.index:
            if "condition" in name:
                rows.append({"lang": name.split("[T.")[1].rstrip("]"), "head": k, "ms": 5 * k,
                             "effect": fit.fe_params[name], "ci_lo": conf.loc[name, 0],
                             "ci_hi": conf.loc[name, 1], "p": fit.pvalues[name]})
    return pd.DataFrame(rows)


def pitch(cm: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for lang in PITCH_LANGUAGES:
        flat = cm[cm.condition == f"{lang}_flat"].set_index("sentence_id")
        resynth = cm[cm.condition == f"{lang}_resynth"].set_index("sentence_id")
        for k in (1, N_HEADS):
            d = flat[f"head_{k}"] - resynth[f"head_{k}"]
            est, lo, hi, ns = hier_boot(d, flat["speaker"], rng)
            per_spk = pd.DataFrame({"d": d, "s": flat["speaker"]}).groupby("s")["d"].agg(["mean", "size"])
            per_spk = per_spk[per_spk["size"] >= MIN_CLIPS_PER_SPEAKER]
            rows.append({"lang": lang, "head": k, "ms": 5 * k, "flat_minus_resynth": est, "ci_lo": lo, "ci_hi": hi,
                         "n_speakers": ns, "speakers_lower": int((per_spk["mean"] < 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    args = ap.parse_args()
    for model in args.models:
        rng = np.random.default_rng(SEED)
        cm = clip_means(model)
        gaps(cm, rng).to_csv(RESULTS / model / "gap_vs_english.csv", index=False)
        mixed_models(cm).to_csv(RESULTS / model / "mixed_model.csv", index=False)
        pitch(cm, rng).to_csv(RESULTS / model / "pitch.csv", index=False)
        print(f"{model}: analyses -> {RESULTS / model}")


if __name__ == "__main__":
    main()
