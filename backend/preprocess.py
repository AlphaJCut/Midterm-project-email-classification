"""English NLP preprocessing for email text."""

import re
import string

import nltk

# Ensure NLTK stopwords are available (download once on first run).
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    try:
        nltk.download("stopwords", quiet=True)
    except Exception:
        pass

# Load stopwords from NLTK; fall back to a built-in list when offline.
try:
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = {
        "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
        "she", "her", "it", "its", "they", "them", "what", "which", "who",
        "this", "that", "these", "those", "am", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "a", "an", "the", "and", "but", "if", "or", "because", "as", "of",
        "at", "by", "for", "with", "about", "to", "from", "in", "out", "on",
        "off", "over", "under", "again", "then", "once", "here", "there",
        "when", "where", "why", "how", "all", "each", "no", "not", "only",
        "so", "than", "too", "very", "can", "will", "just", "should", "now",
    }


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/emails/HTML/digits/punctuation, drop stopwords."""
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)
