#!/bin/sh
# Перевірка prediction'у запитом до працюючого застосунку (етап CD).
set -eu
URL="${1:-http://ml-app:8000}"

echo "Чекаємо, поки застосунок завантажить модель: $URL/health"
i=0
until curl -fsS "$URL/health" | grep -q '"model_loaded":true'; do
  i=$((i + 1))
  if [ "$i" -ge 30 ]; then
    echo "ERROR: застосунок не став готовим за 60 с" >&2
    docker logs --tail 50 ml-app || true
    exit 1
  fi
  sleep 2
done
echo "health OK"

echo "GET $URL/info"
curl -fsS "$URL/info"
echo

echo "POST $URL/predict"
RESP=$(curl -fsS -X POST "$URL/predict" \
  -H 'Content-Type: application/json' \
  -d '{"features": [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]}')
echo "$RESP"

if echo "$RESP" | grep -q '"class_name":"cultivar_0"'; then
  echo "SMOKE TEST PASSED: prediction відповідає очікуваному класу cultivar_0"
else
  echo "ERROR: неочікувана відповідь prediction" >&2
  exit 1
fi
