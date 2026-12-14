"""Build SELA's dataset folders from the frozen midterm_v1 splits, with the test split withheld.

SELA expects split_{train,dev,test}*.csv plus dataset_info.json per dataset. The
agent must never see our test split, so SELA's "test" files are placeholders
copied from the validation (dev) split. The real test split is used only by
the independent replay in sela_baseline/evaluate.py. dataset_info.json is built
from the training split only.
"""

import json
import shutil
from pathlib import Path

import pandas as pd

TASKS = ("california_housing", "credit_g", "kc1")
METRIC = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}
PACKAGES = ("Use only these Python packages: numpy, pandas, scipy, scikit-learn and the standard library "
            "(other ML libraries are not installed).")


def user_requirement(task, target):
    # SELA's own datasets.yaml template, with our primary metric and the shared package list.
    return (f"This is a {task} dataset. Your goal is to predict the target column `{target}`.\n"
            "Perform data analysis, data preprocessing, feature engineering, and modeling to predict the target. \n"
            f"Report {METRIC[task]} on the eval data. Do not plot or make any visualizations.\n{PACKAGES}\n")


def build(prepared_root, run_dir, task):
    """Create run_dir/{data.yaml, datasets.yaml, datasets/<task>/...} for one task."""
    prepared_root, run_dir = Path(prepared_root).resolve(), Path(run_dir).resolve()
    manifest = json.loads((prepared_root / task / "manifest.json").read_text())
    target = manifest["target"]
    data_dir = run_dir / "datasets" / task
    data_dir.mkdir(parents=True, exist_ok=False)
    train = pd.read_csv(prepared_root / task / "train.csv")
    shutil.copyfile(prepared_root / task / "train.csv", data_dir / "split_train.csv")
    dev = pd.read_csv(prepared_root / task / "validation.csv")
    shutil.copyfile(prepared_root / task / "validation.csv", data_dir / "split_dev.csv")
    dev.drop(columns=[target]).to_csv(data_dir / "split_dev_wo_target.csv", index=False)
    dev[[target]].rename(columns={target: "target"}).to_csv(data_dir / "split_dev_target.csv", index=False)
    # Placeholders: SELA's "test" files are copies of dev, so the real test split never reaches the agent.
    for kind in ("", "_wo_target", "_target"):
        shutil.copyfile(data_dir / f"split_dev{kind}.csv", data_dir / f"split_test{kind}.csv")
    metadata = {
        "NumberOfClasses": int(train[target].nunique()),
        "NumberOfFeatures": int(train.shape[1]),
        "NumberOfInstances": int(train.shape[0]),
        "NumberOfInstancesWithMissingValues": int(train.isnull().any(axis=1).sum()),
        "NumberOfMissingValues": int(train.isnull().sum().sum()),
        "NumberOfNumericFeatures": int(train.select_dtypes(include=["number"]).shape[1]),
        "NumberOfSymbolicFeatures": int(train.select_dtypes(include=["object"]).shape[1]),
    }
    info = {"name": task, "description": "", "target_col": target, "metadata": metadata,
            "df_head": train.head().to_string(index=False)}
    (data_dir / "dataset_info.json").write_text(json.dumps(info, indent=4))
    datasets = {"datasets": {task: {"dataset": task, "metric": METRIC[task], "target_col": target,
                                    "user_requirement": user_requirement(task, target)}}}
    import yaml

    (run_dir / "datasets.yaml").write_text(yaml.safe_dump(datasets, sort_keys=False))
    (run_dir / "data.yaml").write_text(yaml.safe_dump({
        "datasets_dir": str(run_dir / "datasets"), "work_dir": str(run_dir / "workspace"), "role_dir": "storage/SELA"}))
    (run_dir / "workspace" / task).mkdir(parents=True)
    return {"task": task, "target": target, "metric": METRIC[task], "maximize": manifest["maximize"],
            "data_dir": str(data_dir), "output_dir": str(run_dir / "workspace" / task)}
