"""Check SD semantics, grouping, and policy-difference units."""

import math

import pytest

from scripts.summarize_experiment_results import (
    descriptive,
    difference,
    policy_differences,
    summarize_metrics,
)


def run(track="original", policy="aide_capped", seed=42, value=0.8):
    return {
        "track": track,
        "task": "kc1",
        "policy": policy,
        "seed": seed,
        "is_reference": False,
        "metrics": {"test": {"accuracy": value}},
    }


def test_single_run_does_not_imply_zero_variability():
    summary = descriptive([0.8])
    assert summary["mean"] == 0.8
    assert summary["sample_sd"] is None
    assert summary["n_values"] == 1


def test_sample_sd_uses_n_minus_one():
    summary = descriptive([1, 2, 3])
    assert summary["mean"] == 2
    assert summary["sample_sd"] == 1


def test_missing_values_are_disclosed_not_imputed_as_zero():
    summary = descriptive([1, None, 3])
    assert summary["mean"] == 2
    assert summary["sample_sd"] == pytest.approx(math.sqrt(2))
    assert summary["missing_values"] == 1
    assert summary["n_records"] == 3


def test_tracks_and_splits_are_not_counted_as_repetitions():
    original, grouped = run(), run(track="grouped", value=0.9)
    original["metrics"]["validation"] = {"accuracy": 0.7}
    summary = summarize_metrics([original, grouped])
    assert len(summary) == 3
    assert all(row["n_values"] == 1 and row["sample_sd"] is None for row in summary)


def test_duplicate_seed_cannot_masquerade_as_repeated_run():
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_metrics([run(), run()])


def test_classification_differences_are_percentage_points():
    delta = difference("accuracy", 0.735, 0.72)
    assert delta["display_difference_a_minus_b"] == pytest.approx(1.5)
    assert delta["display_unit"] == "percentage_points"
    assert delta["favorable_difference_for_a"] > 0


def test_rmse_improvement_has_opposite_sign_to_raw_difference():
    delta = difference("rmse", 0.4, 0.5)
    assert delta["raw_difference_a_minus_b"] == pytest.approx(-0.1)
    assert delta["favorable_difference_for_a"] == pytest.approx(0.1)
    assert delta["display_unit"] == "RMSE_$100000"


def test_single_paired_difference_has_no_estimated_sd():
    result = policy_differences(
        [run(value=0.8), run(policy="equal_allocation", value=0.9)]
    )[0]
    assert result["n_matched_pairs"] == 1
    assert result["sample_sd_of_paired_differences"] is None
    assert result["raw_difference_a_minus_b"] == pytest.approx(-0.1)


def test_actual_matched_repeats_produce_sample_sd_of_differences():
    runs = []
    for seed, a, b in ((42, 0.8, 0.9), (43, 0.7, 0.8), (44, 0.9, 0.7)):
        runs.extend(
            [
                run(seed=seed, value=a),
                run(policy="equal_allocation", seed=seed, value=b),
            ]
        )
    result = policy_differences(runs)[0]
    assert result["n_matched_pairs"] == 3
    assert result["sample_sd_of_paired_differences"] == pytest.approx(math.sqrt(0.03))
