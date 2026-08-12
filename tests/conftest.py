"""Shared fixtures. Every test runs offline against a tiny in-memory corpus."""

import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_api import model as model_module  # noqa: E402

POSITIVE = [
    "I loved this place and would come back",
    "great product and works perfectly",
    "excellent service, very happy",
    "the food was delicious and fresh",
    "wonderful movie, best I have seen",
    "fantastic quality for the price",
    "good battery life and nice screen",
    "highly recommend this to anyone",
    "not bad at all, I am pleased",
    "not disappointed, it works well",
]
NEGATIVE = [
    "terrible experience and rude staff",
    "the product broke after one day",
    "awful movie, complete waste of time",
    "bad quality and poor design",
    "worst service I have ever had",
    "disappointing food, would not return",
    "horrible sound and cheap plastic",
    "do not buy this, it is useless",
    "not good, very disappointing quality",
    "not worth the money at all",
]


@pytest.fixture(scope="session")
def corpus():
    """Small balanced corpus: enough to fit a real pipeline, fast to train."""
    texts = POSITIVE * 4 + NEGATIVE * 4
    labels = [1] * len(POSITIVE) * 4 + [0] * len(NEGATIVE) * 4
    return texts, labels


@pytest.fixture(scope="session")
def pipeline(corpus):
    """A genuinely fitted pipeline, not a mock."""
    texts, labels = corpus
    pipe, _ = model_module.train(texts, labels, test_size=0.25)
    return pipe


@pytest.fixture
def fake_archive():
    """An in-memory zip shaped like the UCI download, for the data loader."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for source in ("amazon_cells", "imdb", "yelp"):
            lines = [f"{t}\t1" for t in POSITIVE[:3]]
            lines += [f"{t}\t0" for t in NEGATIVE[:3]]
            lines.append("a malformed line with no tab")
            lines.append("bad label\t7")
            lines.append("\t1")
            bundle.writestr(
                f"sentiment labelled sentences/{source}_labelled.txt",
                "\n".join(lines),
            )
    return buffer.getvalue()
