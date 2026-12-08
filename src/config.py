from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MANIFEST = DATA / "manifest.csv"

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

MODEL_REPO = "TuKoResearch/AuriStream1B_librilight_ckpt500k"
MODEL_REVISION = "13774eccd8e731a79a8e3158a6bc83c224510160"
TOKENIZER_REPO = "TuKoResearch/WavCochV8192"
TOKENIZER_REVISION = "4785b04ab7e8e3f0747c8ba6abd45a5588ce7d6c"
MODELS = ("trained", "random")
RANDOM_INIT_SEED = 0

SR = 16000
TOKENS_PER_S = 200
HOP = SR // TOKENS_PER_S
CLIP_S = 5.5
CLIP_TOKENS = int(CLIP_S * TOKENS_PER_S)
WARMUP_TOKENS = int(1.0 * TOKENS_PER_S)
N_HEADS = 40

NOISE_FLOOR_PERCENTILE = 5
SPEECH_MARGIN_DB = 10.0
SPEECH_RANGE_DB = 35.0
ONSET_RUN = (8, 10)
PREROLL_S = 0.05
TARGET_RMS = 0.05

N_BOOT = 2000
MIN_CLIPS_PER_SPEAKER = 5
SEED = 1110

# code: (name, family, lexical use of pitch)
LANGUAGES = {
    "en_us": ("English", "Germanic", "intonation only"),
    "de_de": ("German", "Germanic", "intonation only"),
    "nl_nl": ("Dutch", "Germanic", "intonation only"),
    "sv_se": ("Swedish", "Germanic", "word-level pitch"),
    "fr_fr": ("French", "Romance", "intonation only"),
    "es_419": ("Spanish", "Romance", "intonation only"),
    "it_it": ("Italian", "Romance", "intonation only"),
    "pt_br": ("Portuguese", "Romance", "intonation only"),
    "ru_ru": ("Russian", "Slavic", "intonation only"),
    "pl_pl": ("Polish", "Slavic", "intonation only"),
    "cmn_hans_cn": ("Mandarin", "Sino-Tibetan", "tone"),
    "vi_vn": ("Vietnamese", "Austroasiatic", "tone"),
    "ja_jp": ("Japanese", "Japonic", "word-level pitch"),
    "ko_kr": ("Korean", "Koreanic", "word-level pitch"),
    "tr_tr": ("Turkish", "Turkic", "intonation only"),
}
OTHER_LANGUAGES = [l for l in LANGUAGES if l != "en_us"]
PITCH_LANGUAGES = ("en_us", "cmn_hans_cn")

# MFA pretrained models: lang -> (acoustic, dictionary, g2p), each (name, version)
MFA_RELEASES = "https://github.com/MontrealCorpusTools/mfa-models/releases/download"
MFA_MODELS = {
    "en_us": (("english_mfa", "v3.1.0"), ("english_us_mfa", "v3.1.0"), ("english_us_mfa", "v3.0.0")),
    "de_de": (("german_mfa", "v3.0.0"), ("german_mfa", "v3.0.0"), ("german_mfa", "v3.0.0")),
    "nl_nl": (("dutch_cv", "v2.0.0"), ("dutch_cv", "v2.0.0"), None),
    "sv_se": (("swedish_mfa", "v3.0.0"), ("swedish_mfa", "v3.0.0"), ("swedish_mfa", "v3.0.0")),
    "fr_fr": (("french_mfa", "v3.0.0"), ("french_mfa", "v3.0.0"), ("french_mfa", "v3.0.0")),
    "es_419": (("spanish_mfa", "v3.3.0"), ("spanish_latin_america_mfa", "v3.3.0"),
               ("spanish_latin_america_mfa", "v3.3.0")),
    "it_it": (("italian_cv", "v2.0.0"), ("italian_cv", "v2.0.0"), None),
    "pt_br": (("portuguese_mfa", "v2.0.0"), ("portuguese_brazil_mfa", "v2.0.0"),
              ("portuguese_brazil_mfa", "v2.0.0")),
    "ru_ru": (("russian_mfa", "v2.0.0"), ("russian_mfa", "v2.0.0"), ("russian_mfa", "v2.0.0")),
    "pl_pl": (("polish_mfa", "v2.0.0"), ("polish_mfa", "v2.0.0"), ("polish_mfa", "v2.0.0")),
    "cmn_hans_cn": (("mandarin_mfa", "v3.0.0"), ("mandarin_china_mfa", "v3.0.0"),
                    ("mandarin_china_mfa", "v3.0.0")),
    "vi_vn": (("vietnamese_mfa", "v2.0.0"), ("vietnamese_mfa", "v2.0.0"), ("vietnamese_hanoi_mfa", "v2.0.0")),
    "ja_jp": (("japanese_mfa", "v3.0.0"), ("japanese_mfa", "v3.0.0"), ("japanese_mfa", "v2.0.1a")),
    "ko_kr": (("korean_mfa", "v2.0.0"), ("korean_mfa", "v2.0.0"), ("korean_mfa", "v2.0.0")),
    "tr_tr": (("turkish_mfa", "v2.0.0"), ("turkish_mfa", "v2.0.0"), ("turkish_mfa", "v2.0.0")),
}
MFA_EXTRA_FLAGS = {"ko_kr": ["--no_tokenization"]}
