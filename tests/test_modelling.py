import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from medpredict.datasets import DISEASES, load
from medpredict.evaluation import choose_model
from medpredict.metrics import at_threshold, cv_standard_error, threshold_for_sensitivity
from medpredict.models import MODEL_NAMES, build


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_handles_missing_values(name):
    disease = DISEASES["heart"]
    x, y = load("heart")
    model = build(name, disease.numeric, disease.categorical).fit(x[:200], y[:200])
    holes = x[200:].mask(np.random.default_rng(0).random(x[200:].shape) < 0.2)
    p = model.predict_proba(holes)[:, 1]
    assert np.isfinite(p).all()
    assert roc_auc_score(y[200:], p) > 0.75


def test_imputer_only_learns_from_the_training_rows():
    disease = DISEASES["diabetes"]
    x, y = load("diabetes")
    model = build("logreg", disease.numeric, disease.categorical).fit(x[:100], y[:100])
    imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["simpleimputer"]
    np.testing.assert_allclose(imputer.statistics_, x[:100].median())


def test_threshold_reaches_the_target_sensitivity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    threshold = threshold_for_sensitivity(y, p, 0.9)
    assert at_threshold(y, p, threshold)["sensitivity"] >= 0.9
    assert at_threshold(y, p, threshold + 1e-9)["sensitivity"] < at_threshold(y, p, threshold)["sensitivity"]


def test_metrics_at_threshold():
    scores = at_threshold([1, 1, 1, 0, 0], [0.9, 0.8, 0.1, 0.7, 0.2], 0.5)
    assert scores["sensitivity"] == pytest.approx(2 / 3)
    assert scores["specificity"] == 0.5
    assert scores["accuracy"] == 0.6


def test_standard_error_is_larger_than_the_naive_one():
    scores = [0.8, 0.85, 0.9, 0.82, 0.88]
    assert cv_standard_error(scores, 0.2) > np.std(scores, ddof=1) / np.sqrt(5)


def test_simplest_model_wins_a_draw_but_not_a_defeat():
    def results(**auc):
        return {name: {"scores": {"auc": value}, "auc_se": 0.01} for name, value in auc.items()}
    assert choose_model(results(logreg=0.900, svm=0.90, forest=0.90, xgboost=0.905)) == "logreg"
    assert choose_model(results(logreg=0.80, svm=0.82, forest=0.90, xgboost=0.905)) == "forest"
