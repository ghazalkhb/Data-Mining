"""Selection, metric, and test-data isolation checks for the local evaluator."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluate_original_test_splits import (
    score_predictions,
    select_by_validation,
)


def test_selection_uses_validation_only_and_ignores_buggy_nodes():
    nodes = [
        {"id": "buggy", "is_buggy": True, "metric": 1.0},
        {"id": "first", "is_buggy": False, "metric": 0.8},
        {"id": "second", "is_buggy": False, "metric": 0.8},
        {"id": "worse", "is_buggy": False, "metric": 0.7},
    ]
    assert select_by_validation(nodes, maximize=True)["id"] == "first"
    assert select_by_validation(nodes, maximize=False)["id"] == "worse"


def test_missing_validation_scores_do_not_produce_a_selected_solution():
    with pytest.raises(ValueError, match="No completed"):
        select_by_validation([{"is_buggy": False, "metric": None}], maximize=True)


def test_rmse_uses_original_units():
    result = score_predictions("california_housing", [0.0, 2.0], [0.0, 0.0])
    assert result["rmse"] == pytest.approx(np.sqrt(2))
    assert result["units"] == "$100,000"


def test_credit_positive_class_is_bad_not_good():
    result = score_predictions(
        "credit_g", ["bad", "bad", "good", "good"], ["bad", "good", "good", "good"]
    )
    assert result["accuracy"] == 0.75
    assert result["positive_recall"] == 0.5
    assert result["positive_precision"] == 1.0
    assert result["positive_f1"] == pytest.approx(2 / 3)
    assert result["confusion_matrix_negative_positive"] == [[2, 0], [1, 1]]


def test_majority_predictor_has_zero_defect_recall():
    result = score_predictions("kc1", [False, True], [False, False])
    assert result["balanced_accuracy"] == 0.5
    assert result["positive_recall"] == result["positive_f1"] == 0.0


@pytest.mark.parametrize("predictions", [[[False], [True]], ["unknown", "unknown"]])
def test_invalid_prediction_shape_or_labels_are_rejected(predictions):
    with pytest.raises(ValueError):
        score_predictions("kc1", [False, True], predictions)


def test_nonfinite_regression_predictions_are_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        score_predictions("california_housing", [0.0], [np.nan])


def test_worker_blocks_model_csv_reads_outside_fitting_inputs(tmp_path):
    workspace, output = tmp_path / "workspace", tmp_path / "output"
    (workspace / "input").mkdir(parents=True)
    output.mkdir()
    (workspace / "input/train.csv").write_text("feature,target\n1,0\n")
    (workspace / "input/validation.csv").write_text("feature,target\n2,1\n")
    features = tmp_path / "queries.csv"
    features.write_text("feature\n3\n")
    (tmp_path / "forbidden.csv").write_text("target\n1\n")
    source = workspace / "solution.py"
    source.write_text("import pandas as pd\npd.read_csv('../forbidden.csv')\n")
    script = Path(__file__).resolve().parents[1] / "evaluate_original_test_splits.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--worker",
            str(source),
            str(workspace),
            str(output),
            str(features),
            "target",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    result = json.loads((output / "execution.json").read_text())
    assert result["status"] == "error"
    assert len(result["blocked_accesses"]) == 1
    assert "PermissionError" in result["error"]
