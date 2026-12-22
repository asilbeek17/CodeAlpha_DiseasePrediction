"""The four classifiers with their preprocessing and search grids."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# From simple to complex. choose_model() relies on this order.
MODEL_NAMES = {
    "logreg": "Logistic regression",
    "svm": "SVM",
    "forest": "Random forest",
    "xgboost": "XGBoost",
}

GRIDS = {
    "logreg": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]},
    "svm": {"model__estimator__C": [0.1, 1, 10], "model__estimator__gamma": [0.003, 0.01, 0.03, 0.1]},
    "forest": {"model__min_samples_leaf": [1, 3, 8], "model__max_features": ["sqrt", 0.5]},
    "xgboost": {"model__max_depth": [1, 2, 4], "model__n_estimators": [100, 300], "model__reg_lambda": [1, 10]},
}


def _classifier(name, seed):
    if name == "logreg":
        return LogisticRegression(max_iter=5000)
    if name == "svm":
        # An SVM only gives distances to the boundary, the wrapper turns them into probabilities.
        return CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False, cv=5)
    if name == "forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=seed)
    raise ValueError(f"unknown model: {name}")


def build(name, numeric, categorical, seed=0):
    """Preprocessing and classifier in one object.

    Imputation and scaling are part of the pipeline on purpose. Computed on the
    whole table beforehand, they would leak information from the test folds.
    """
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", _classifier(name, seed))])


def tune(name, x, y, numeric, categorical, seed=0, n_jobs=1):
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    search = GridSearchCV(build(name, numeric, categorical, seed), GRIDS[name],
                          scoring="roc_auc", cv=folds, n_jobs=n_jobs)
    return search.fit(x, y)
