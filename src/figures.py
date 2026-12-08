"""Figures in figures/: gap at 200 ms, peak distance vs phone duration, within/between-phone gaps, vowel onsets."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import FIGURES, LANGUAGES, RESULTS

TEXT, TEXT2, GRID, ZERO = "#1c2333", "#5a6273", "#e3e6ec", "#8a91a0"
PITCH_COLOUR = {"tone": "#c0392b", "word-level pitch": "#e08e2b", "intonation only": "#5b7aa6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#9aa1ad",
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white"})


def name(lang: str) -> str:
    return LANGUAGES[lang][0]


def colour(lang: str) -> str:
    return PITCH_COLOUR[LANGUAGES[lang][2]]


def pitch_legend(ax, loc: str) -> None:
    ax.legend(handles=[Patch(color=c, label=k) for k, c in PITCH_COLOUR.items()], loc=loc, fontsize=9)


def gap_200ms() -> None:
    trained = pd.read_csv(RESULTS / "trained" / "gap_vs_english.csv").query("head == 40").set_index("lang")
    random = pd.read_csv(RESULTS / "random" / "gap_vs_english.csv").query("head == 40").set_index("lang")
    order = trained["gap"].sort_values().index
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    y = np.arange(len(order))
    for yi, lang in zip(y, order):
        r = trained.loc[lang]
        ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=colour(lang), lw=2, zorder=2)
        ax.scatter(r.gap, yi, s=40, color=colour(lang), zorder=3)
        ax.scatter(random.loc[lang, "gap"], yi, s=22, marker="D", color=ZERO, zorder=3)
    ax.set_yticks(y, [name(l) for l in order])
    ax.axvline(0, color=ZERO, lw=1)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("gap vs English at 200 ms (nats per token)")
    handles = [Patch(color=c, label=k) for k, c in PITCH_COLOUR.items()]
    handles.append(plt.Line2D([], [], marker="D", ls="", color=ZERO, label="random weights"))
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    fig.savefig(FIGURES / "gap_200ms.png")
    plt.close(fig)


def peak() -> None:
    pk = pd.read_csv(RESULTS / "trained" / "peak.csv")
    en_ms = pd.read_csv(RESULTS / "phones" / "phone_durations.csv").set_index("lang").loc["en_us", "mean_ms"]
    offsets = {"es_419": (4, 6), "it_it": (-14, -14), "ko_kr": (4, 6), "fr_fr": (-34, 7), "ja_jp": (-14, 8),
               "vi_vn": (6, -3), "pt_br": (6, -14), "ru_ru": (4, -12), "pl_pl": (-26, 6), "de_de": (4, 6)}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    xs = np.linspace(60, 90, 10)
    ax.plot(xs, xs, color="#9aa1ad", ls="--", lw=1.2)
    ax.text(89, 92, "peak = 1 phone\nof the language", fontsize=9, color=TEXT2, ha="right", va="bottom")
    ax.axhline(en_ms, color="#00a383", lw=1.5)
    ax.text(60.5, en_ms - 4.5, f"1 English phone ({en_ms:.0f} ms)", fontsize=9, color="#00a383")
    for r in pk.itertuples():
        ax.scatter(r.phone_ms, r.peak_ms, s=36, color=colour(r.lang), zorder=3, edgecolor="white", linewidth=0.6)
        ax.annotate(name(r.lang), (r.phone_ms, r.peak_ms), xytext=offsets.get(r.lang, (4, 3)),
                    textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlim(60, 90)
    ax.set_ylim(40, 120)
    pitch_legend(ax, "upper left")
    ax.set_xlabel("mean phone duration of the language (ms)")
    ax.set_ylabel("prediction distance of the largest gap (ms)")
    ax.grid(color=GRID, zorder=0)
    fig.savefig(FIGURES / "peak.png")
    plt.close(fig)


def boundary() -> None:
    s = pd.read_csv(RESULTS / "trained" / "boundary_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, (title, kind) in zip(axes, (("Vowels", "vowel"), ("Consonants", "consonant"))):
        for cat, col, label in ((f"same_{kind}", "#1d4f91", "inside the current phone"),
                                (f"new_{kind}", "#e0601f", "into a new phone")):
            g = s[(s.category == cat) & (s.ms <= 150)].groupby("ms")["gap"]
            m, half = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
            ax.plot(m.index, m, color=col, lw=2.4, marker="o", ms=4, label=label)
            ax.fill_between(m.index, m - half, m + half, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=ZERO, lw=1)
        ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
        ax.set_xlabel("prediction distance (ms)")
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("gap vs English (nats)\nmean over languages")
    axes[1].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "within_vs_new_phone.png")
    plt.close(fig)


def vowel_onset() -> None:
    v = pd.read_csv(RESULTS / "trained" / "vowel_onset.csv").sort_values("extra_gap")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    y = np.arange(len(v))
    for yi, r in zip(y, v.itertuples()):
        ax.barh(yi, r.extra_gap, height=0.65, color=colour(r.lang), zorder=2)
        ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=TEXT, lw=1.2, zorder=3)
    ax.set_yticks(y, [name(l) for l in v.lang])
    ax.axvline(0, color=ZERO, lw=1)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("extra gap at vowel onsets (nats, 50 ms ahead)")
    pitch_legend(ax, "lower right")
    fig.savefig(FIGURES / "vowel_onset.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    gap_200ms()
    peak()
    boundary()
    vowel_onset()
    print(f"figures -> {FIGURES}")


if __name__ == "__main__":
    main()
