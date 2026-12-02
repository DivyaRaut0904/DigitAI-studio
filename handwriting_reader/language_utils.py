"""Language and numeral helpers for the handwriting reader."""

import re

LANGUAGES = {
    "Auto Detect": None,
    "English": "en",
    "Marathi": "mr",
    "Hindi": "hi",
    "Gujarati": "gu",
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Odia": "or",
    "Punjabi": "pa",
    "Assamese": "as",
    "Urdu": "ur",
}

_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
_LATIN_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def to_devanagari_digits(value: object) -> str:
    return str(value).translate(_DEVANAGARI_DIGITS)


def to_latin_digits(value: str) -> str:
    return value.translate(_LATIN_DIGITS)


def extract_single_digit(text: str) -> str | None:
    """Return one isolated numeric glyph from OCR text, not a number in prose."""
    normalized = to_latin_digits(text)
    compact = re.sub(r"[\s`*_~.,!?;:|।\-–—(){}\[\]#]+", "", normalized)
    return compact if len(compact) == 1 and compact in "0123456789" else None


def supported_languages() -> tuple[str, ...]:
    return tuple(language for language in LANGUAGES if language != "Auto Detect")
