import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score


def at_threshold(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, np.asarray(p) >= threshold, labels=[0, 1]).ravel()
    return {
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "accuracy": (tp + tn) / len(y),
    }


def threshold_for_sensitivity(y, p, target):
    """Highest threshold that still finds at least `target` of the sick patients."""
    sick = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    needed = int(np.ceil(target * len(sick) - 1e-9))
    return float(sick[needed - 1])


def summary(y, p):
    return {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), **at_threshold(y, p, 0.5)}


def cv_standard_error(scores, test_share):
    """Standard error of repeated cross-validation scores.

    The folds share training data, so std / sqrt(n) is far too small. This is
    the correction by Nadeau and Bengio (2003).
    """
    scores = np.asarray(scores)
    return float(np.sqrt((1 / len(scores) + test_share / (1 - test_share)) * scores.var(ddof=1)))


def bootstrap_auc(y, p, rounds=2000, seed=0):
    """95% interval of the AUC on a fixed test set."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    scores = []
    for _ in range(rounds):
        i = rng.integers(len(y), size=len(y))
        if 0 < y[i].sum() < len(y):
            scores.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]
