import re
import html
import pandas as pd
import numpy as np
from typing import Tuple

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def extract_urls(text: str) -> list[str]:
    return URL_PATTERN.findall(text)


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" [URL] ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\[\]]", " ", text)
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


def extract_numeric_features(text: str) -> dict:
    urls = extract_urls(text)
    words = text.split()
    upper_chars = sum(1 for c in text if c.isupper())
    total_chars = max(len(text), 1)
    return {
        "text_length": len(text),
        "word_count": len(words),
        "url_count": len(urls),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "uppercase_ratio": upper_chars / total_chars,
        "dollar_count": text.count("$"),
        "digit_ratio": sum(c.isdigit() for c in text) / total_chars,
    }


def build_feature_matrix(texts: pd.Series) -> Tuple[pd.DataFrame, list[str]]:
    numeric_rows = [extract_numeric_features(t) for t in texts]
    return pd.DataFrame(numeric_rows)
