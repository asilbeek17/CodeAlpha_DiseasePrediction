import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from medpredict.datasets import DISEASES
from medpredict.models import MODEL_NAMES

COLORS = {"logreg": "#257de0", "svm": "#f47230", "forest": "#00b894", "xgboost": "#f2a600", "baseline": "#8a8a8a"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "savefig.dpi": 150,
})


def _save(figure, path):
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def disease_report(disease, y, results, chosen, path):
    """ROC curves of all models, plus calibration and feature importance of the chosen one."""
    figure, (roc, calibration, importance) = plt.subplots(1, 3, figsize=(14, 4.4))

    for name, result in results.items():
        # Average the repetitions first: one prediction per patient, each from models that did not see them.
        fpr, tpr, _ = roc_curve(y, result["oof"].mean(axis=0))
        label = MODEL_NAMES.get(name, "Baseline (" + " + ".join(disease.baseline) + ")")
        roc.plot(fpr, tpr, color=COLORS[name], linewidth=2, label=label, linestyle="--" if name == "baseline" else "-")
    roc.plot([0, 1], [0, 1], color=GRID, linewidth=1, zorder=0)
    roc.set(title="ROC curve", xlabel="healthy patients flagged by mistake", ylabel="sick patients found")
    roc.legend(frameon=False, loc="lower right", fontsize=9)

    p = results[chosen]["oof"].mean(axis=0)
    actual, predicted = calibration_curve(y, p, n_bins=8, strategy="quantile")
    calibration.plot([0, 1], [0, 1], color="#b5b5b5", linewidth=1, linestyle="--")
    calibration.plot(predicted, actual, color=COLORS[chosen], linewidth=2, marker="o", markersize=8, markeredgecolor="white")
    calibration.set(title=f"Can the probabilities be trusted? ({MODEL_NAMES[chosen]})",
                    xlabel="predicted probability", ylabel="actual share of sick patients",
                    xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))

    labels = {f.name: f.label for f in disease.features}
    top = sorted(results[chosen]["importance"].items(), key=lambda item: item[1])[-10:]
    importance.barh([labels[name] for name, _ in top], [value for _, value in top], color=COLORS[chosen], height=0.6)
    importance.set(title="Drop in AUC when a feature is shuffled")
    importance.tick_params(axis="y", length=0, labelcolor=INK)
    importance.spines["left"].set_visible(False)

    for ax in (roc, calibration):
        ax.grid(color=GRID, linewidth=0.8)
    importance.grid(axis="x", color=GRID, linewidth=0.8)
    _save(figure, path)


def overview(metrics, path):
    figure, axes = plt.subplots(1, len(DISEASES), figsize=(12, 2.9), sharey=True)
    order = ["baseline", *MODEL_NAMES]
    for ax, (key, disease) in zip(axes, DISEASES.items()):
        for row, name in enumerate(order):
            result = metrics[key]["models"][name]
            auc, error = result["scores"]["auc"], result["auc_se"]
            ax.plot([auc - error, min(auc + error, 1)], [row, row], color=COLORS[name], linewidth=2)
            ax.plot(auc, row, "o", color=COLORS[name], markersize=9, markeredgecolor="white")
            ax.annotate(f"{auc:.3f}", (auc, row), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        ax.set_yticks(range(len(order)), [MODEL_NAMES.get(n, "Baseline") for n in order])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set(title=disease.title, ylim=(len(order) - 0.5, -0.8))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.spines["left"].set_visible(False)
        ax.margins(x=0.15)
    figure.supxlabel("AUC, mean and standard error from repeated nested cross-validation", fontsize=10, color=MUTED)
    _save(figure, path)
