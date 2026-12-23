"""The 14 languages of the base model and their FLEURS names."""

FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS = {
    "ar": "ar_eg",
    "de": "de_de",
    "el": "el_gr",
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "it": "it_it",
    "ja": "ja_jp",
    "ko": "ko_kr",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "pt": "pt_br",
    "vi": "vi_vn",
    "zh": "cmn_hans_cn",
}
# Written without spaces between words: scored by characters.
SCORED_BY_CHARACTER = frozenset({"ja", "zh"})
