"""Shared text preprocessing for the ticket-triage lab."""
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

PLACEHOLDERS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), " EMAILTOKEN "),
    (re.compile(r"(?i)\bord-\d{6}\b"), " ORDERIDTOKEN "),
    (re.compile(r"(?i)\be-\d{3}\b"), " ERRORCODETOKEN "),
    (re.compile(r"\$\d+(?:\.\d{2})?"), " MONEYTOKEN "),
]

CONTRACTIONS = {"n't": "not", "ca": "can", "wo": "will"}
KEEP = {"not", "no", "nor"}
STOPWORDS = set(stopwords.words("english")) - KEEP

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


def normalize(text: str) -> str:
    """Apply placeholders, then lower-case."""
    for pattern, repl in PLACEHOLDERS:
        text = pattern.sub(repl, text)
    return text.lower()


def preprocess(text: str, method: str = "lemma") -> list:
    """Return a list of normalized tokens."""
    if method not in {"lemma", "stem", "none"}:
        raise ValueError(f"unknown method: {method!r}")

    tokens = word_tokenize(normalize(text))
    tokens = [CONTRACTIONS.get(token, token) for token in tokens]
    tokens = [token for token in tokens
              if token.isalnum() and token not in STOPWORDS]

    if method == "lemma":
        tokens = [
            _lemmatizer.lemmatize(
                _lemmatizer.lemmatize(token, pos="v"), pos="n"
            )
            for token in tokens
        ]
    elif method == "stem":
        tokens = [_stemmer.stem(token) for token in tokens]

    return tokens
