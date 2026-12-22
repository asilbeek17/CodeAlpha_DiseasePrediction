"""Fit the final models on all patients and store them in models/.

    python train.py                       # the models chosen by evaluate.py
    python train.py diabetes --model xgboost
"""

import argparse
import json
from pathlib import Path

from medpredict.datasets import DISEASES
from medpredict.models import MODEL_NAMES
from medpredict.predictor import fit_and_save

METRICS = Path(__file__).resolve().parent / "reports" / "metrics.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("diseases", nargs="*", help=", ".join(DISEASES))
    parser.add_argument("--model", choices=MODEL_NAMES, help="overrides the choice made by evaluate.py")
    args = parser.parse_args()
    unknown = set(args.diseases) - set(DISEASES)
    if unknown:
        parser.error(f"unknown disease: {', '.join(sorted(unknown))}")

    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    for key in args.diseases or DISEASES:
        name = args.model or metrics.get(key, {}).get("chosen")
        if name is None:
            parser.error(f"run evaluate.py {key} first or pass --model")
        _, info = fit_and_save(key, name)
        print(f"{key}: {MODEL_NAMES[name]}, {info['params']}, screening threshold {info['threshold']:.3f}")


if __name__ == "__main__":
    main()
