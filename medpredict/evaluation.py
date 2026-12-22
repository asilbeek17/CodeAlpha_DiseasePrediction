"""Nested cross-validation.

These datasets have 300 to 800 patients. With a single 80/20 split the result
depends more on the random seed than on the model, so every patient is
predicted several times, always by a model that has not seen them:

  outer loop   measures performance (5 folds, repeated)
  inner loop   picks hyperparameters and the decision threshold
"""

import numpy as np
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

from medpredict.metrics import at_threshold, cv_standard_error, summary, threshold_for_sensitivity
from medpredict.models import MODEL_NAMES, build, tune

FOLDS = 5


def _run_fold(name, disease, x, y, train, test, seed):
    numeric, categorical = disease.numeric, disease.categorical
    if name == "baseline":
        columns = list(disease.baseline)
        numeric = [c for c in columns if c in numeric]
        categorical = [c for c in columns if c in categorical]
        model = build("logreg", numeric, categorical).fit(x.iloc[train], y.iloc[train])
        p = model.predict_proba(x.iloc[test])[:, 1]
        return {"p": p, "scores": summary(y.iloc[test], p)}

    model = tune(name, x.iloc[train], y.iloc[train], numeric, categorical, seed).best_estimator_
    p = model.predict_proba(x.iloc[test])[:, 1]
    inner = StratifiedKFold(FOLDS, shuffle=True, random_state=seed + 1)
    p_inner = cross_val_predict(model, x.iloc[train], y.iloc[train], cv=inner, method="predict_proba")[:, 1]
    threshold = threshold_for_sensitivity(y.iloc[train], p_inner, disease.target_sensitivity)

    scores = summary(y.iloc[test], p)
    scores.update({f"screening_{k}": v for k, v in at_threshold(y.iloc[test], p, threshold).items()})
    importance = permutation_importance(model, x.iloc[test], y.iloc[test], scoring="roc_auc",
                                        n_repeats=5, random_state=seed)
    return {"p": p, "scores": scores, "importance": importance.importances_mean}


def nested_cv(disease, x, y, repeats=4, n_jobs=-1, seed=0):
    """Return {model: {"scores", "auc_se", "oof", "importance"}} including the baseline."""
    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=repeats, random_state=seed)
    splits = list(splitter.split(x, y))     # the same splits for every model
    results = {}
    for name in ["baseline", *MODEL_NAMES]:
        folds = Parallel(n_jobs=n_jobs)(
            delayed(_run_fold)(name, disease, x, y, train, test, i) for i, (train, test) in enumerate(splits))
        oof = np.zeros((repeats, len(y)))
        for i, ((_, test), fold) in enumerate(zip(splits, folds)):
            oof[i // FOLDS, test] = fold["p"]
        keys = folds[0]["scores"]
        aucs = [fold["scores"]["auc"] for fold in folds]
        results[name] = {
            "scores": {k: float(np.nanmean([fold["scores"][k] for fold in folds])) for k in keys},
            "auc_se": cv_standard_error(aucs, 1 / FOLDS),
            "oof": oof,
        }
        if name != "baseline":
            importance = np.mean([fold["importance"] for fold in folds], axis=0)
            results[name]["importance"] = dict(zip(disease.names, importance.tolist()))
    return results


def choose_model(results):
    """The simplest model that is within one standard error of the best AUC."""
    best = max(MODEL_NAMES, key=lambda name: results[name]["scores"]["auc"])
    limit = results[best]["scores"]["auc"] - results[best]["auc_se"]
    return next(name for name in MODEL_NAMES if results[name]["scores"]["auc"] >= limit)
