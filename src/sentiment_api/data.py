"""Dataset loading for the UCI Sentiment Labelled Sentences corpus.

3,000 sentences (1,000 each from Amazon, IMDB, Yelp), balanced 50/50 between
positive and negative. The raw data is not committed to this repo; the loader
downloads it on first use and caches it under data/.

Source: Kotzias et al., "From Group to Individual Labels using Deep Features",
KDD 2015. https://archive.ics.uci.edu/dataset/331
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
SOURCES = ("amazon_cells", "imdb", "yelp")
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ARCHIVE = DATA_DIR / "sentiment_labelled_sentences.zip"


def download(force=False) -> Path:
    """Fetch the archive into data/ unless it is already cached."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() and not force:
        return ARCHIVE
    with urllib.request.urlopen(URL, timeout=60) as response:
        ARCHIVE.write_bytes(response.read())
    return ARCHIVE


def load(archive=None):
    """Return (texts, labels, sources) parsed from the archive.

    `archive` may be a path or any file-like object, so tests can pass an
    in-memory zip and never touch the network.

    Lines without a tab are skipped rather than crashing the load: the raw
    files contain a few malformed rows, and losing three sentences is a better
    outcome than a training run that dies on row 812.
    """
    if archive is None:
        archive = download()
    elif isinstance(archive, (str, Path)):
        archive = Path(archive)
    texts, labels, sources = [], [], []
    with zipfile.ZipFile(archive) as bundle:
        for source in SOURCES:
            name = f"sentiment labelled sentences/{source}_labelled.txt"
            raw = bundle.read(name).decode("utf-8", errors="replace")
            for line in raw.splitlines():
                if "\t" not in line:
                    continue
                text, _, label = line.rpartition("\t")
                text, label = text.strip(), label.strip()
                if not text or label not in {"0", "1"}:
                    continue
                texts.append(text)
                labels.append(int(label))
                sources.append(source)
    if not texts:
        raise ValueError(f"No usable rows parsed from {archive}")
    return texts, labels, sources


def load_from_bytes(data: bytes):
    """Parse an in-memory archive. Used by tests so they never hit the network."""
    return load(io.BytesIO(data))
