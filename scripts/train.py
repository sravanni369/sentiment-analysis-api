"""Train the sentiment model and write the artifact plus its metrics.

Run: python scripts/train.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentiment_api import data, model  # noqa: E402


def main():
    texts, labels, sources = data.load()
    print(f"loaded {len(texts)} sentences from {len(set(sources))} sources")

    pipeline, metrics = model.train(texts, labels)
    print(f"\naccuracy {metrics.accuracy}  roc_auc {metrics.roc_auc}")
    print(f"train {metrics.n_train}  test {metrics.n_test}\n")
    print(metrics.report)

    path = model.save(pipeline)
    metrics_path = Path(path).parent / "metrics.json"
    metrics_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
    print(f"saved model   -> {path} ({path.stat().st_size / 1024:.0f} KB)")
    print(f"saved metrics -> {metrics_path}")

    top = model.top_features(pipeline, n=8)
    print("\ntop positive:", ", ".join(t for t, _ in top["positive"]))
    print("top negative:", ", ".join(t for t, _ in top["negative"]))


if __name__ == "__main__":
    main()
