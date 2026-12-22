"""Local web demo.

    python app.py          then open http://127.0.0.1:8000
"""

import argparse
from functools import lru_cache

import numpy as np
from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from medpredict.datasets import DISEASES, load
from medpredict.models import MODEL_NAMES
from medpredict.predictor import Predictor

app = Flask(__name__, template_folder="medpredict/templates", static_folder="medpredict/static")
predictor = lru_cache(Predictor)
dataset = lru_cache(load)


@app.get("/")
def index():
    return redirect(url_for("page", key="heart"))


@app.get("/<key>")
def page(key):
    if key not in DISEASES:
        abort(404)
    model = predictor(key)
    return render_template("index.html", diseases=DISEASES.values(), disease=DISEASES[key],
                           model_name=MODEL_NAMES[model.info["model"]], low=model.low, high=model.high)


@app.get("/api/<key>/example")
def example(key):
    """A random real patient from the dataset."""
    if key not in DISEASES:
        abort(404)
    x, y = dataset(key)
    i = int(np.random.default_rng().integers(len(x)))
    values = {name: None if np.isnan(value) else float(f"{value:.6g}") for name, value in x.iloc[i].items()}
    return jsonify(values=values, diagnosis=bool(y.iloc[i]))


@app.post("/api/<key>")
def predict(key):
    if key not in DISEASES:
        abort(404)
    values = request.get_json(silent=True)
    if not isinstance(values, dict):
        return jsonify(error="Send a JSON object with feature values."), 400
    model = predictor(key)
    try:
        row, warnings = model.parse(values)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    return jsonify(
        probability=float(model.probability(row)[0]),
        threshold=model.threshold,
        warnings=warnings,
        missing=int(row.isna().sum(axis=1).iloc[0]),
        effects=[{"label": f.label, "effect": effect} for f, effect in model.explain(row)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    for disease in DISEASES:
        predictor(disease)      # fail now rather than on the first click
    app.run(port=args.port)
