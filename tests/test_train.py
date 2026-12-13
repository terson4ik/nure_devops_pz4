import json

import train


def test_dataset_is_valid():
    X, y, features = train.load_dataset()
    assert X.shape[1] == 13
    assert len(features) == 13
    assert len(X) == len(y)
    assert len(X) >= 50
    assert set(y.tolist()) <= {0, 1, 2}


def test_params_file_has_required_keys():
    params = train.load_params()
    assert {"test_size", "random_state", "model"} <= set(params)
    assert "n_estimators" in params["model"]


def test_run_creates_artifacts(model_dir):
    assert (model_dir / "model.joblib").is_file()
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert metrics["build"] == "pytest"
    assert len(metrics["data_sha256"]) == 64
