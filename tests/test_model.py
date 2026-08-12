"""Model and data-loader tests. No network, no committed corpus needed."""

import pytest

from sentiment_api import data, model as model_module


def test_predict_returns_one_result_per_input(pipeline):
    out = model_module.predict(pipeline, ["great product", "terrible service"])
    assert len(out) == 2
    assert set(out[0]) == {"label", "positive_probability", "confidence"}


def test_predict_separates_clear_sentiment(pipeline):
    positive, negative = model_module.predict(
        pipeline, ["excellent service, very happy", "worst service I have ever had"]
    )
    assert positive["label"] == "positive"
    assert negative["label"] == "negative"


def test_confidence_is_never_below_half(pipeline):
    """confidence is max(p, 1-p), so it cannot be under 0.5 by construction."""
    out = model_module.predict(pipeline, ["a b c", "great", "awful"])
    assert all(0.5 <= r["confidence"] <= 1.0 for r in out)


def test_label_agrees_with_probability(pipeline):
    for result in model_module.predict(pipeline, ["good", "bad", "fine"]):
        expected = "positive" if result["positive_probability"] >= 0.5 else "negative"
        assert result["label"] == expected


def test_metrics_are_populated(corpus):
    texts, labels = corpus
    _, metrics = model_module.train(texts, labels, test_size=0.25)
    assert 0.0 <= metrics.accuracy <= 1.0
    assert metrics.n_train + metrics.n_test == len(texts)
    assert "precision" in metrics.report


def test_top_features_returns_both_classes(pipeline):
    top = model_module.top_features(pipeline, n=5)
    assert len(top["positive"]) == 5
    assert len(top["negative"]) == 5
    # Positive weights sort above negative ones, or the sign convention flipped.
    assert top["positive"][0][1] > top["negative"][0][1]


def test_save_and_load_round_trip(pipeline, tmp_path):
    path = model_module.save(pipeline, tmp_path / "m.joblib")
    reloaded = model_module.load(path)
    before = model_module.predict(pipeline, ["great product"])
    after = model_module.predict(reloaded, ["great product"])
    assert before == after


def test_load_missing_model_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train one first"):
        model_module.load(tmp_path / "nope.joblib")


def test_loader_skips_malformed_rows(fake_archive):
    """Three junk lines per source file must be dropped, not crash the load."""
    texts, labels, sources = data.load_from_bytes(fake_archive)
    assert len(texts) == len(labels) == len(sources) == 18  # 6 good rows x 3 files
    assert set(labels) == {0, 1}
    assert set(sources) == {"amazon_cells", "imdb", "yelp"}
    assert all(t.strip() for t in texts)


def test_loader_rejects_an_empty_archive():
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for source in data.SOURCES:
            bundle.writestr(f"sentiment labelled sentences/{source}_labelled.txt", "")
    with pytest.raises(ValueError, match="No usable rows"):
        data.load_from_bytes(buffer.getvalue())


def test_negation_bigrams_are_learned(pipeline):
    """"not bad" must not inherit the sentiment of "bad".

    This is the whole reason ngram_range goes to 2. If this test fails, the
    model has collapsed to unigrams and negation is being ignored.
    """
    not_bad, not_good = model_module.predict(pipeline, ["not bad", "not good"])
    assert not_bad["positive_probability"] > not_good["positive_probability"]


def test_out_of_vocabulary_text_lands_near_chance(pipeline):
    """Unknown words carry no signal, so the score must sit near 0.5.

    Pinned deliberately: on the full corpus "the screen is gorgeous" scores
    0.524 because 'gorgeous' is below min_df and never entered the vocabulary.
    The model is not allowed to look confident about text it cannot represent.
    """
    result = model_module.predict(pipeline, ["zzzqqq wubbleflarn xyzzyplugh"])[0]
    assert result["confidence"] < 0.75
