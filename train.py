#!/usr/bin/env python
"""Навчання моделі (етап CT).

Використання: python train.py --out /model [--tag PR-1-5]
Зберігає в каталог --out: model.joblib та metrics.json.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "wine.csv"
PARAMS_PATH = ROOT / "params.json"


def load_params(path=PARAMS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dataset(path=DATA_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        features = [c for c in reader.fieldnames if c != "target"]
        rows = list(reader)
    X = np.array([[float(r[c]) for c in features] for r in rows])
    y = np.array([int(r["target"]) for r in rows])
    return X, y, features


def train_model(params=None, data_path=DATA_PATH):
    params = params or load_params()
    X, y, features = load_dataset(data_path)
    seed = params["random_state"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=seed, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(random_state=seed, **params["model"]),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return {"model": model, "features": features}, metrics


def run(out_dir, params=None, tag="local", data_path=DATA_PATH):
    params = params or load_params()
    bundle, metrics = train_model(params, data_path)
    metrics.update(
        {
            "build": tag,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
            "params": params,
        }
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "model.joblib")
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Навчання моделі (CT)")
    parser.add_argument("--out", required=True, help="каталог для model.joblib та metrics.json")
    parser.add_argument("--tag", default="local", help="мітка збірки (напр. PR-1-5)")
    args = parser.parse_args()
    metrics = run(args.out, tag=args.tag)
    print(f"Модель збережено в {args.out}")
    print(json.dumps({k: metrics[k] for k in ("accuracy", "f1_macro", "build")}, indent=2))


if __name__ == "__main__":
    main()
