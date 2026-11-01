"""Deterministic shared train/validation/test splits for the three local tasks."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

TASKS = {
    "california_housing": (
        "california_housing.csv",
        "MedHouseVal",
        "regression",
        "rmse",
    ),
    "credit_g": ("dataset_31_credit-g.arff", "class", "classification", "accuracy"),
    "kc1": ("kc1.arff", "defects", "classification", "accuracy"),
}


def prepare(data_dir, destination, seed=42):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    tasks = {}
    for name, (filename, target, kind, metric) in TASKS.items():
        source = Path(data_dir) / filename
        if source.suffix == ".arff":
            records, _ = arff.loadarff(source)
            frame = pd.DataFrame(records)
            for column in frame.select_dtypes(include="object"):
                frame[column] = frame[column].map(
                    lambda v: v.decode() if isinstance(v, bytes) else v
                )
        else:
            frame = pd.read_csv(source)
        # Some distributions of KC1 name the target 'problems' or 'class'.
        if target not in frame:
            target = frame.columns[-1]
        indices = list(range(len(frame)))
        train_val, test = train_test_split(
            indices,
            test_size=0.2,
            random_state=seed,
            stratify=frame[target] if kind == "classification" else None,
        )
        train, validation = train_test_split(
            train_val,
            test_size=0.25,
            random_state=seed,
            stratify=frame.iloc[train_val][target]
            if kind == "classification"
            else None,
        )
        folder = destination / name
        folder.mkdir()
        for split, rows in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        ):
            frame.iloc[rows].to_csv(folder / f"{split}.csv", index=False)
        manifest = {
            "name": name,
            "target": target,
            "kind": kind,
            "metric": metric,
            "maximize": kind == "classification",
            "split_seed": seed,
            "rows": {"train": train, "validation": validation, "test": test},
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        tasks[name] = {
            "path": str(folder.resolve()),
            "rows": len(frame),
            "target": target,
        }
    return tasks


def task_description(manifest, seed):
    return (
        f"Build a {manifest['kind']} model to predict column {manifest['target']!r}. "
        "Read ./input/train.csv and ./input/validation.csv. Train only on train.csv; "
        "evaluate every experiment on exactly validation.csv without changing the split. "
        f"Use {manifest['metric']} as the validation metric and print its numeric value clearly. "
        f"Use random_state={seed} wherever supported. Fit preprocessing only on training data, "
        "and handle unseen categorical levels and missing values. Do not use other data, "
        "network resources, or test data. Provide a top-level predict(X) function accepting a "
        "pandas DataFrame of feature columns and returning a one-dimensional array of "
        "predicted labels (classification) or values (regression). Keep fitted preprocessing "
        "and the model accessible to this function. Available ML packages: numpy, pandas, "
        "scipy, scikit-learn. Use only those packages and the Python standard library."
    )
