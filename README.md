# ml-lab4: CI/CD/CT Pipeline

Застосунок з елементом ШІ: класифікація сорту вина (датасет UCI Wine) за 13 хімічними ознаками.

- `app/main.py` - HTTP API (FastAPI): `GET /health`, `GET /info`, `POST /predict`
- `train.py` - навчання (CT), зберігає `model.joblib` та `metrics.json`
- `quality_gate.py` - quality gate: порівняння accuracy з порогом
- `Jenkinsfile` - pipeline: CI -> CT -> Quality Gate -> CD (Gitea + Jenkins)
- `.github/workflows/ci.yaml` - GitHub Actions: збірка, тести, Docker-образ
- `docker-compose.yaml` - Gitea та Jenkins у контейнерах

Приклад запиту:

    curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
      -d '{"features": [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]}'
