"""Final models: fitting, saving, loading and explaining predictions."""

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from medpredict.datasets import DISEASES, load
from medpredict.metrics import threshold_for_sensitivity
from medpredict.models import build, tune

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def _versions():
    return {"python": ".".join(platform.python_version_tuple()[:2]),
            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numpy": np.__version__}


def fit_and_save(key, name, params=None):
    """Fit `name` on all patients. Without `params` the hyperparameters are searched first."""
    disease = DISEASES[key]
    x, y = load(key)
    if params is None:
        params = tune(name, x, y, disease.numeric, disease.categorical, n_jobs=-1).best_params_
    model = build(name, disease.numeric, disease.categorical).set_params(**params)
    folds = StratifiedKFold(5, shuffle=True, random_state=1)
    p = cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
    threshold = threshold_for_sensitivity(y, p, disease.target_sensitivity)
    model.fit(x, y)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{key}.joblib")
    info = {"model": name, "params": params, "threshold": threshold, "versions": _versions()}
    (MODEL_DIR / f"{key}.json").write_text(json.dumps(info, indent=2) + "\n")
    return model, info


class Predictor:
    def __init__(self, key):
        self.disease = DISEASES[key]
        info_file = MODEL_DIR / f"{key}.json"
        if not info_file.exists():
            raise FileNotFoundError(f"{info_file} is missing, create it with: python train.py {key}")
        info = json.loads(info_file.read_text())
        model_file = MODEL_DIR / f"{key}.joblib"
        if info["versions"] == _versions() and model_file.exists():
            self.model = joblib.load(model_file)
        else:
            # Pickled models are only reliable with the exact library versions
            # that wrote them. Refitting takes a second, so do that instead.
            print(f"refitting the {key} model for the installed library versions")
            self.model, info = fit_and_save(key, info["model"], info["params"])
        self.info = info
        self.threshold = info["threshold"]

        x, _ = load(key)
        self.low, self.high = x.min(), x.max()
        typical = x.median()
        for column in self.disease.categorical:
            typical[column] = x[column].mode()[0]
        self.typical = typical

    def parse(self, values):
        """Check a {feature: value} dict. Returns (one-row DataFrame, warnings), blanks become NaN."""
        unknown = set(values) - set(self.disease.names)
        if unknown:
            raise ValueError(f"unknown feature: {', '.join(sorted(unknown))}")
        row, warnings = {}, []
        for feature in self.disease.features:
            raw = values.get(feature.name)
            if raw is None or str(raw).strip() == "":
                row[feature.name] = np.nan
                continue
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{feature.label}: {raw!r} is not a number") from None
            if not np.isfinite(value):
                raise ValueError(f"{feature.label}: {raw!r} is not a number")
            if feature.categorical and value not in feature.choices:
                allowed = ", ".join(f"{k} = {v}" for k, v in feature.choices.items())
                raise ValueError(f"{feature.label}: use one of {allowed}")
            low, high = self.low[feature.name], self.high[feature.name]
            if not low <= value <= high:
                warnings.append(f"{feature.label}: {value:g} is outside the training data ({low:g} to {high:g})")
            row[feature.name] = value
        if all(np.isnan(v) for v in row.values()):
            raise ValueError("Enter at least one value.")
        return pd.DataFrame([row], columns=self.disease.names), warnings

    def probability(self, frame):
        return self.model.predict_proba(frame[self.disease.names])[:, 1]

    def explain(self, row, top=6):
        """What moved this prediction, compared with a typical patient of the dataset.

        Each value is swapped for the typical one (median or most common) and the
        change in probability is recorded. Positive numbers raised the risk.
        Effects of strongly related features are split up or hidden by this, so
        it is a rough guide and says nothing about causes.
        """
        given = [f for f in self.disease.features if not np.isnan(row.iloc[0][f.name])]
        variants = pd.concat([row] * (len(given) + 1), ignore_index=True)
        for i, feature in enumerate(given, 1):
            variants.loc[i, feature.name] = self.typical[feature.name]
        p = self.probability(variants)
        effects = [(feature, float(p[0] - p[i])) for i, feature in enumerate(given, 1)]
        effects = [e for e in effects if abs(e[1]) >= 0.005]
        return sorted(effects, key=lambda e: -abs(e[1]))[:top]
