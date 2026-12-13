"""Виводить у stdout датасет Wine (UCI) з scikit-learn у форматі CSV.

Використання: python scripts/make_dataset.py > data/wine.csv
"""
import csv
import sys

from sklearn.datasets import load_wine


def main():
    ds = load_wine()
    names = [n.replace("/", "_") for n in ds.feature_names]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(names + ["target"])
    for row, target in zip(ds.data, ds.target):
        writer.writerow([float(v) for v in row] + [int(target)])


if __name__ == "__main__":
    main()
