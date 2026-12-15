"""Shared text preprocessing used by BOTH the notebook (training) and the Streamlit app (inference).

Keeping one implementation guarantees the app cleans text exactly the way the
model was trained to see it.
"""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations carry meaning, so they are NOT removed with the other stop words.
_KEEP = {"not", "no", "nor", "never", "nothing", "none", "cannot"}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - _KEEP

_stemmer = PorterStemmer()
_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


def clean_text(text: str) -> str:
    """lowercase -> strip html/urls -> keep letters only -> drop stop words/1-letter tokens -> stem."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = text.replace("'", "")           # don't -> dont, it's -> its
    text = _NON_ALPHA.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    tokens = [_stem(t) for t in text.split() if len(t) > 1 and t not in STOP_WORDS]
    return " ".join(tokens)
