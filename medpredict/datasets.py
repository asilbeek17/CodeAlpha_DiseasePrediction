"""The three datasets: loading, cleaning and a description of every feature."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    unit: str = ""
    choices: dict = field(default_factory=dict)     # value -> text, only for categorical features

    @property
    def categorical(self):
        return bool(self.choices)


@dataclass(frozen=True)
class Disease:
    key: str
    title: str
    positive: str           # what y = 1 means
    features: tuple
    baseline: tuple         # a simple model on these features is the bar to beat
    target_sensitivity: float

    @property
    def names(self):
        return [f.name for f in self.features]

    @property
    def categorical(self):
        return [f.name for f in self.features if f.categorical]

    @property
    def numeric(self):
        return [f.name for f in self.features if not f.categorical]


YES_NO = {0: "no", 1: "yes"}

HEART = Disease(
    key="heart",
    title="Heart disease",
    positive="a coronary artery narrowed by more than 50%",
    features=(
        Feature("age", "Age", "years"),
        Feature("sex", "Sex", choices={0: "female", 1: "male"}),
        Feature("cp", "Chest pain", choices={
            1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "no pain (asymptomatic)"}),
        Feature("trestbps", "Resting blood pressure", "mm Hg"),
        Feature("chol", "Cholesterol", "mg/dl"),
        Feature("fbs", "Fasting blood sugar above 120 mg/dl", choices=YES_NO),
        Feature("restecg", "Resting ECG", choices={
            0: "normal", 1: "ST-T wave abnormality", 2: "left ventricular hypertrophy"}),
        Feature("thalach", "Highest heart rate in stress test", "bpm"),
        Feature("exang", "Chest pain during exercise", choices=YES_NO),
        Feature("oldpeak", "ST depression after exercise", "mm"),
        Feature("slope", "ST slope at peak exercise", choices={1: "rising", 2: "flat", 3: "falling"}),
        Feature("ca", "Major vessels seen in fluoroscopy", "0 to 3"),
        Feature("thal", "Thallium scan", choices={3: "normal", 6: "fixed defect", 7: "reversible defect"}),
    ),
    baseline=("age", "sex"),
    target_sensitivity=0.90,
)

DIABETES = Disease(
    key="diabetes",
    title="Diabetes",
    positive="diabetes diagnosed within five years",
    features=(
        Feature("pregnancies", "Pregnancies"),
        Feature("glucose", "Glucose, 2 h after sugar drink", "mg/dl"),
        Feature("blood_pressure", "Diastolic blood pressure", "mm Hg"),
        Feature("skin_thickness", "Skin fold at triceps", "mm"),
        Feature("insulin", "Insulin, 2 h after sugar drink", "µU/ml"),
        Feature("bmi", "Body mass index", "kg/m²"),
        Feature("pedigree", "Family history score"),
        Feature("age", "Age", "years"),
    ),
    baseline=("glucose",),
    target_sensitivity=0.90,
)

_CELL_TRAITS = ("radius", "texture", "perimeter", "area", "smoothness", "compactness",
                "concavity", "concave points", "symmetry", "fractal dimension")

BREAST = Disease(
    key="breast",
    title="Breast cancer",
    positive="a malignant tumour",
    features=tuple(
        Feature(f"{prefix}{trait}{suffix}", f"{trait.capitalize()} ({kind})")
        for prefix, suffix, kind in (("mean ", "", "mean"), ("", " error", "std. error"), ("worst ", "", "worst"))
        for trait in _CELL_TRAITS
    ),
    baseline=("mean radius",),
    target_sensitivity=0.97,
)

DISEASES = {d.key: d for d in (HEART, DIABETES, BREAST)}
HOSPITALS = {"cleveland": "Cleveland", "hungarian": "Budapest", "switzerland": "Zurich/Basel", "va": "Long Beach"}


def load_heart(hospital="cleveland"):
    frame = pd.read_csv(DATA_DIR / "heart" / f"{hospital}.data", names=HEART.names + ["num"],
                        na_values="?", sep=r"[,\s]+", engine="python")
    # Nobody has a cholesterol or blood pressure of 0: it stands for "not measured".
    # In the Swiss file this affects every single cholesterol value.
    frame[["chol", "trestbps"]] = frame[["chol", "trestbps"]].replace(0, np.nan)
    # num grades the disease from 0 to 4. Most studies, and this one, ask only "any or none".
    return frame[HEART.names].astype(float), (frame["num"] > 0).astype(int)


def load_diabetes():
    frame = pd.read_csv(DATA_DIR / "diabetes.csv")
    # Same problem here. Insulin is missing for almost half of the patients.
    impossible = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
    frame[impossible] = frame[impossible].replace(0, np.nan)
    return frame[DIABETES.names].astype(float), frame["outcome"].astype(int)


def load_breast():
    data = load_breast_cancer(as_frame=True)
    # scikit-learn codes malignant as 0 and benign as 1. Flip it, so that 1 is
    # the disease everywhere and "sensitivity" means what it should.
    return data.data[BREAST.names], 1 - data.target


def load(key):
    return {"heart": load_heart, "diabetes": load_diabetes, "breast": load_breast}[key]()
