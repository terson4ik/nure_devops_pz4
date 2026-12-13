#!/usr/bin/env python
"""Quality gate між CT та CD: порівнює метрику нової моделі з порогом.

Коди виходу: 0 - поріг пройдено, 1 - метрика гірша за поріг, 2 - помилка вхідних даних.
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Quality gate")
    parser.add_argument("--metrics", required=True, help="шлях до metrics.json")
    parser.add_argument("--metric", default="accuracy", help="назва метрики")
    parser.add_argument("--threshold", type=float, required=True, help="мінімально допустиме значення")
    args = parser.parse_args(argv)

    path = Path(args.metrics)
    if not path.is_file():
        print(f"QUALITY GATE ERROR: файл {path} не знайдено", file=sys.stderr)
        return 2
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if args.metric not in metrics:
        print(f"QUALITY GATE ERROR: метрики '{args.metric}' немає у {path}", file=sys.stderr)
        return 2

    value = float(metrics[args.metric])
    if value >= args.threshold:
        print(f"QUALITY GATE PASSED: {args.metric}={value:.4f} >= {args.threshold:.4f}")
        return 0
    print(f"QUALITY GATE FAILED: {args.metric}={value:.4f} < {args.threshold:.4f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
