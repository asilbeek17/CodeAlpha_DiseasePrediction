"""Predict from the command line.

    python predict.py heart age=63 sex=1 cp=4 trestbps=145 thalach=120
    python predict.py diabetes --csv samples/diabetes_patients.csv
    python predict.py heart --features

Values you do not know can be left out.
"""

import argparse
import sys

import pandas as pd

from medpredict.datasets import DISEASES
from medpredict.predictor import Predictor


def describe(feature):
    if feature.categorical:
        return ", ".join(f"{k} = {v}" for k, v in feature.choices.items())
    return feature.unit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("disease", choices=DISEASES)
    parser.add_argument("values", nargs="*", metavar="feature=value")
    parser.add_argument("--csv", help="table with one patient per row")
    parser.add_argument("--features", action="store_true", help="list the features and their codes")
    args = parser.parse_args()
    disease = DISEASES[args.disease]

    if args.features:
        for feature in disease.features:
            print(f"{feature.name:25s}{feature.label:40s}{describe(feature)}")
        return
    predictor = Predictor(args.disease)

    if args.csv:
        table = pd.read_csv(args.csv)
        for i, record in enumerate(table.to_dict("records"), 1):
            record = {k: "" if pd.isna(v) else v for k, v in record.items()}
            row, warnings = predictor.parse(record)
            p = predictor.probability(row)[0]
            flag = "above" if p >= predictor.threshold else "below"
            print(f"patient {i}: {p:6.1%}  {flag} the screening threshold" + "".join(f"\n  note: {w}" for w in warnings))
        return

    if not all("=" in value for value in args.values):
        parser.error("write values as feature=value, for example age=63")
    row, warnings = predictor.parse(dict(value.split("=", 1) for value in args.values))
    p = predictor.probability(row)[0]
    print(f"Estimated probability of {disease.positive}: {p:.1%}")
    print(f"Screening threshold: {predictor.threshold:.1%} ({'above' if p >= predictor.threshold else 'below'})")
    for feature, effect in predictor.explain(row):
        print(f"  {feature.label:40s}{effect:+.1%}")
    for warning in warnings:
        print(f"note: {warning}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
