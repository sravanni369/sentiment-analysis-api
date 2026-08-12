# Sentiment Analysis API

FastAPI service that scores short text as positive or negative, using TF-IDF features and logistic regression. Ships with the trained model, so the container answers requests the moment it starts.

**Measured on a held-out split: 84.2% accuracy, ROC-AUC 0.906.** Those numbers come from `models/metrics.json`, written by the training run. They are not estimates.

## What it does

```bash
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Arrived broken and support never replied."}'
```
```json
{"label":"negative","positive_probability":0.2426,"confidence":0.7574}
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness plus model readiness, reported separately |
| `/predict` | POST | Score one string |
| `/predict/batch` | POST | Score up to 256 strings in one call |
| `/model/features` | GET | Strongest learned terms per class |
| `/docs` | GET | Interactive OpenAPI docs (FastAPI built-in) |

## Architecture

```mermaid
flowchart LR
    A[POST /predict] --> B[Pydantic validation]
    B --> C{model loaded?}
    C -- no --> D[503 + reason]
    C -- yes --> E[TF-IDF 1-2 grams]
    E --> F[Logistic regression]
    F --> G[label + probability + confidence]
```

The model loads once at startup rather than per request. A joblib load costs roughly 200 ms, which would otherwise dominate the latency of every call.

## Why a linear model

A fine-tuned transformer would buy a few points of accuracy on this corpus and cost a GPU, a 400 MB image, and orders of magnitude more inference latency. It would also stop being inspectable. `/model/features` reads the learned coefficients straight out of the classifier, which is how you catch a model that has latched onto a data artifact rather than sentiment:

```
positive: great, good, love, nice, best, awesome, delicious, film
negative: not, bad, poor, worst, awful, don, disappointing, terrible
```

Bigrams are included for one specific reason. "not good" and "not bad" invert the unigram they contain, and a unigram-only model cannot represent that at all. The learned weights confirm it worked: `not bad` scores +2.31 while `not good` scores -2.85 and bare `not` scores -6.36.

## Known limitations

Stated plainly, because they are the interesting part.

**Out-of-vocabulary text drifts to chance.** The vocabulary is 4,508 terms learned from 2,400 training sentences. "The battery lasts all day and the screen is gorgeous" scores 0.466 and is labelled negative, which is wrong. The cause is not negation handling; it is that `gorgeous` fell below `min_df=2` and never entered the vocabulary, so the sentence was scored on filler words alone and drifted just below the 0.5 threshold.

**This is why every response carries `confidence`.** That example returns a confidence of 0.534, barely above a coin flip. A caller that routes anything under, say, 0.70 to human review will catch these. A caller that reads only `label` will not. `test_out_of_vocabulary_text_lands_near_chance` pins this behaviour so a future change cannot make the model quietly confident about text it cannot represent.

**The corpus is short product and film reviews.** Performance on long documents, sarcasm, or domain-specific language is unmeasured, and unmeasured is not the same as good.

## Run it

```bash
pip install -r requirements-dev.txt
python scripts/train.py          # downloads the corpus, trains, writes models/
uvicorn sentiment_api.api:app --reload --port 8000 --app-dir src
```

Docker:

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## Tests

```bash
pytest
```

23 tests, all offline. No network, no server, no committed corpus required. They cover the model contract (label agrees with probability, confidence never below 0.5, save/load round-trips), the data loader (malformed rows skipped, empty archive rejected), and the API surface (503 rather than 500 when the model is missing, batch cap enforced at exactly 256, all-blank batches rejected).

The service is deliberately tested in its degraded state too. A container that crash-loops on a missing artifact tells your orchestrator nothing; one that starts and reports `"status":"degraded"` tells it everything.

## Data

3,000 labelled sentences, 1,000 each from Amazon, IMDB and Yelp, balanced 50/50. Downloaded on first training run and cached under `data/`; not committed here.

Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). From group to individual labels using deep features. *Proceedings of the 21th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 597–606. https://doi.org/10.1145/2783258.2783380

## Next steps

- Calibrate probabilities with Platt scaling or isotonic regression, then check whether `confidence` means what it claims.
- Add a neutral band instead of forcing every input across a hard 0.5 threshold.
- Benchmark against a distilled transformer to quantify what the linear model actually costs in accuracy.
- Structured request logging with latency percentiles, which is what you would need before running this anywhere real.
