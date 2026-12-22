import json

import numpy as np
import pytest

from app import app
from medpredict import predictor as predictor_module
from medpredict.datasets import DISEASES, load
from medpredict.predictor import Predictor

SICK = {"age": 63, "sex": 1, "cp": 4, "thalach": 110, "exang": 1, "oldpeak": 3, "slope": 2, "ca": 2, "thal": 7}
HEALTHY = {"age": 40, "sex": 0, "cp": 2, "thalach": 175, "exang": 0, "oldpeak": 0, "slope": 1, "ca": 0, "thal": 3}


@pytest.fixture
def client():
    return app.test_client()


@pytest.mark.parametrize("key", DISEASES)
def test_page_example_and_prediction(client, key):
    assert client.get(f"/{key}").status_code == 200
    values = client.get(f"/api/{key}/example").get_json()["values"]
    result = client.post(f"/api/{key}", json=values).get_json()
    assert 0 <= result["probability"] <= 1
    assert result["warnings"] == []


def test_order_of_two_obvious_patients(client):
    sick = client.post("/api/heart", json=SICK).get_json()
    healthy = client.post("/api/heart", json=HEALTHY).get_json()
    assert sick["probability"] > 0.9 and healthy["probability"] < 0.1
    assert sick["missing"] == 4


@pytest.mark.parametrize("values", [{}, {"age": ""}, {"age": "old"}, {"age": "nan"}, {"cp": 9}, {"shoe_size": 42}, [1, 2]])
def test_bad_input_is_refused(client, values):
    response = client.post("/api/heart", json=values)
    assert response.status_code == 400 and response.get_json()["error"]


def test_values_outside_the_training_data_give_a_warning(client):
    assert "outside" in client.post("/api/heart", json={"age": 12}).get_json()["warnings"][0]


def test_unknown_disease(client):
    assert client.get("/flu").status_code == 404


def test_model_is_refitted_when_library_versions_differ(tmp_path, monkeypatch):
    info = json.loads((predictor_module.MODEL_DIR / "heart.json").read_text())
    x, _ = load("heart")
    expected = Predictor("heart").probability(x[:20])
    info["versions"]["sklearn"] = "0.1"
    (tmp_path / "heart.json").write_text(json.dumps(info))
    (tmp_path / "heart.joblib").write_bytes(b"cannot be unpickled")
    monkeypatch.setattr(predictor_module, "MODEL_DIR", tmp_path)
    np.testing.assert_allclose(Predictor("heart").probability(x[:20]), expected, atol=1e-3)
