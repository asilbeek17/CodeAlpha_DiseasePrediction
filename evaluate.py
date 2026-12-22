"""Compare the models with nested cross-validation and write reports/.

    python evaluate.py                 # all three diseases
    python evaluate.py heart --repeats 1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from medpredict import plots
from medpredict.datasets import DISEASES, HOSPITALS, Disease, load, load_heart
from medpredict.evaluation import choose_model, nested_cv
from medpredict.metrics import at_threshold, bootstrap_auc
from medpredict.models import MODEL_NAMES, tune

REPORTS = Path(__file__).resolve().parent / "reports"
# Hardly ever recorded outside Cleveland.
CLEVELAND_ONLY = ("slope", "ca", "thal")


def other_hospitals():
    """Train on Cleveland, test on hospitals the model has never seen."""
    x, y = load_heart("cleveland")
    heart = DISEASES["heart"]
    basic = Disease(heart.key, heart.title, heart.positive,
                    tuple(f for f in heart.features if f.name not in CLEVELAND_ONLY),
                    heart.baseline, heart.target_sensitivity)
    result = {}
    for version, disease in (("all_13_features", heart), ("10_basic_features", basic)):
        for name in MODEL_NAMES:
            model = tune(name, x[disease.names], y, disease.numeric, disease.categorical, n_jobs=-1)
            for hospital in list(HOSPITALS)[1:]:
                x_new, y_new = load_heart(hospital)
                p = model.predict_proba(x_new[disease.names])[:, 1]
                result.setdefault(version, {}).setdefault(name, {})[hospital] = {
                    "auc": roc_auc_score(y_new, p),
                    "auc_95": bootstrap_auc(y_new, p),
                    "actual_rate": float(y_new.mean()),
                    "predicted_rate": float(p.mean()),
                    **at_threshold(y_new, p, 0.5),
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("diseases", nargs="*", help=", ".join(DISEASES))
    parser.add_argument("--repeats", type=int, default=4, help="repetitions of the outer 5-fold loop")
    args = parser.parse_args()
    unknown = set(args.diseases) - set(DISEASES)
    if unknown:
        parser.error(f"unknown disease: {', '.join(sorted(unknown))}")

    REPORTS.mkdir(exist_ok=True)
    metrics_file = REPORTS / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}

    for key in args.diseases or DISEASES:
        disease, start = DISEASES[key], time.time()
        x, y = load(key)
        results = nested_cv(disease, x, y, repeats=args.repeats)
        chosen = choose_model(results)
        print(f"\n{disease.title}: {len(y)} patients, {y.mean():.0%} positive, {time.time() - start:.0f}s")
        print(f"{'':22s}{'AUC':>14s}{'accuracy':>10s}{'sens.':>8s}{'spec.':>8s}{'Brier':>8s}")
        for name, r in results.items():
            s = r["scores"]
            print(f"{MODEL_NAMES.get(name, 'baseline'):22s}{s['auc']:8.3f} ±{r['auc_se']:.3f}{s['accuracy']:10.3f}"
                  f"{s['sensitivity']:8.3f}{s['specificity']:8.3f}{s['brier']:8.3f}{'  <- chosen' if name == chosen else ''}")
        metrics[key] = {
            "patients": len(y), "positive_rate": float(y.mean()), "chosen": chosen,
            "models": {name: {"scores": r["scores"], "auc_se": r["auc_se"]} for name, r in results.items()},
            "importance": results[chosen]["importance"],
        }
        plots.disease_report(disease, np.asarray(y), results, chosen, REPORTS / f"{key}.png")
        if key == "heart":
            metrics["other_hospitals"] = other_hospitals()
            for version, models in metrics["other_hospitals"].items():
                for name, hospitals in models.items():
                    print(f"{version:18s}{name:9s}" + "".join(
                        f"  {h} {r['auc']:.3f} [{r['auc_95'][0]:.2f}-{r['auc_95'][1]:.2f}]" for h, r in hospitals.items()))
        metrics_file.write_text(json.dumps(metrics, indent=2) + "\n")
    if all(key in metrics for key in DISEASES):
        plots.overview(metrics, REPORTS / "overview.png")


if __name__ == "__main__":
    main()
