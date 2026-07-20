from __future__ import annotations

import re
import unicodedata


SERBIAN_LATIN_CHARS = "a-zA-Z\u010d\u0107\u017e\u0161\u0111\u010c\u0106\u017d\u0160\u0110"
PUNCT_RE = re.compile(rf"[^0-9{SERBIAN_LATIN_CHARS}\s]")
MULTISPACE_RE = re.compile(r"\s+")


CYR_TO_LAT = str.maketrans(
    {
        "\u0430": "a",
        "\u0431": "b",
        "\u0432": "v",
        "\u0433": "g",
        "\u0434": "d",
        "\u0452": "\u0111",
        "\u0435": "e",
        "\u0436": "\u017e",
        "\u0437": "z",
        "\u0438": "i",
        "\u0458": "j",
        "\u043a": "k",
        "\u043b": "l",
        "\u0459": "lj",
        "\u043c": "m",
        "\u043d": "n",
        "\u045a": "nj",
        "\u043e": "o",
        "\u043f": "p",
        "\u0440": "r",
        "\u0441": "s",
        "\u0442": "t",
        "\u045b": "\u0107",
        "\u0443": "u",
        "\u0444": "f",
        "\u0445": "h",
        "\u0446": "c",
        "\u0447": "\u010d",
        "\u045f": "d\u017e",
        "\u0448": "\u0161",
        "\u0410": "A",
        "\u0411": "B",
        "\u0412": "V",
        "\u0413": "G",
        "\u0414": "D",
        "\u0402": "\u0110",
        "\u0415": "E",
        "\u0416": "\u017d",
        "\u0417": "Z",
        "\u0418": "I",
        "\u0408": "J",
        "\u041a": "K",
        "\u041b": "L",
        "\u0409": "Lj",
        "\u041c": "M",
        "\u041d": "N",
        "\u040a": "Nj",
        "\u041e": "O",
        "\u041f": "P",
        "\u0420": "R",
        "\u0421": "S",
        "\u0422": "T",
        "\u040b": "\u0106",
        "\u0423": "U",
        "\u0424": "F",
        "\u0425": "H",
        "\u0426": "C",
        "\u0427": "\u010c",
        "\u040f": "D\u017e",
        "\u0428": "\u0160",
    }
)


def cyrillic_to_latin(text: str) -> str:
    return text.translate(CYR_TO_LAT)


def normalize_serbian_text(text: str, keep_diacritics: bool = True) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = cyrillic_to_latin(text)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    if not keep_diacritics:
        text = strip_diacritics(text)
    return text


def strip_diacritics(text: str) -> str:
    replacements = str.maketrans(
        {
            "\u010d": "c",
            "\u0107": "c",
            "\u017e": "z",
            "\u0161": "s",
            "\u0111": "dj",
        }
    )
    return text.translate(replacements)


def has_diacritic_issue(reference: str, prediction: str) -> bool:
    ref_norm = normalize_serbian_text(reference, keep_diacritics=False)
    pred_norm = normalize_serbian_text(prediction, keep_diacritics=False)
    return ref_norm == pred_norm and normalize_serbian_text(reference) != normalize_serbian_text(prediction)
