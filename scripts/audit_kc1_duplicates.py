"""Inspect exact KC1 feature groups and saved split overlap without model calls."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "Data/kc1.arff"
    prepared = ROOT / "prepared_data/kc1"
    output = ROOT / "reports/kc1_data_audit"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((prepared / "manifest.json").read_text())
    raw, _ = arff.loadarff(source)
    raw = pd.DataFrame(raw)
    raw["defects"] = raw["defects"].map(lambda x: x.decode().lower() == "true")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
    frames = []
    features = list(raw.columns.drop("defects"))
    for split in ("train", "validation", "test"):
        frame = pd.read_csv(prepared / f"{split}.csv")
        expected = raw.iloc[manifest["rows"][split]].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            frame, expected, check_exact=False, rtol=1e-12, atol=1e-12
        )
        frame["source_row"] = manifest["rows"][split]
        frame["split"] = split
        frame["split_row"] = np.arange(len(frame))
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    assert data.source_row.nunique() == len(data) == len(raw)
    assert not data[features + ["defects"]].isna().any().any()
    data["feature_group"] = data.groupby(features, sort=True, dropna=False).ngroup()
    groups = data.groupby("feature_group").agg(
        rows=("defects", "size"),
        positive=("defects", "sum"),
        distinct_labels=("defects", "nunique"),
        splits=("split", "nunique"),
    )
    groups["negative"] = groups.rows - groups.positive
    for split in ("train", "validation", "test"):
        groups[split + "_rows"] = (
            data[data.split == split]
            .groupby("feature_group")
            .size()
            .reindex(groups.index, fill_value=0)
        )
    groups["conflicting_labels"] = groups.distinct_labels > 1
    counts = {
        "rows": len(data),
        "features": len(features),
        "unique_feature_patterns": len(groups),
        "repeated_feature_groups": int((groups.rows > 1).sum()),
        "rows_in_repeated_feature_groups": int(
            groups.loc[groups.rows > 1, "rows"].sum()
        ),
        "unique_labeled_rows": len(data.drop_duplicates(features + ["defects"])),
        "redundant_exact_labeled_rows": int(
            data.duplicated(features + ["defects"]).sum()
        ),
        "conflicting_feature_groups": int(groups.conflicting_labels.sum()),
        "rows_in_conflicting_feature_groups": int(
            groups.loc[groups.conflicting_labels, "rows"].sum()
        ),
        "largest_feature_group": int(groups.rows.max()),
        "feature_groups_spanning_splits": int((groups.splits > 1).sum()),
        "rows_in_groups_spanning_splits": int(
            groups.loc[groups.splits > 1, "rows"].sum()
        ),
    }
    overlaps = []
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        a, b = data[data.split == left], data[data.split == right]
        shared = set(a.feature_group) & set(b.feature_group)
        same_labels = set(zip(a.feature_group, a.defects))
        cross_conflict = sum(
            len(
                set(a.loc[a.feature_group == g, "defects"])
                | set(b.loc[b.feature_group == g, "defects"])
            )
            > 1
            for g in shared
        )
        overlaps.append(
            {
                "left": left,
                "right": right,
                "shared_feature_groups": len(shared),
                "left_rows_with_shared_features": int(
                    a.feature_group.isin(shared).sum()
                ),
                "right_rows_with_shared_features": int(
                    b.feature_group.isin(shared).sum()
                ),
                "right_rows_with_identical_features_and_label_in_left": sum(
                    (g, y) in same_labels for g, y in zip(b.feature_group, b.defects)
                ),
                "shared_groups_with_mixed_labels_across_pair": int(cross_conflict),
            }
        )
    train = data[data.split == "train"]
    val = data[data.split == "validation"].sort_values("split_row")
    seen = val.feature_group.isin(set(train.feature_group)).to_numpy()
    y = val.defects.to_numpy()
    majority = bool(train.defects.mean() > 0.5)
    group_majority = (
        train.groupby("feature_group")
        .defects.mean()
        .map(lambda x: majority if x == 0.5 else bool(x > 0.5))
    )
    lookup = (
        val.feature_group.map(group_majority).fillna(majority).astype(bool).to_numpy()
    )
    validation = []
    predictors = {
        "train_majority": np.full(len(val), majority),
        "exact_feature_lookup_train_only": lookup,
    }
    for policy in ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware"):
        p = (
            ROOT
            / "reports/selected_solution_audit/kc1"
            / policy
            / "original/validation_predictions.npy"
        )
        if p.exists():
            predictors[policy] = np.load(p, allow_pickle=False)
    for name, predictions in predictors.items():
        assert predictions.shape == y.shape
        row = {"predictor": name}
        for label, mask in (
            ("all", np.ones(len(y), dtype=bool)),
            ("seen_in_train", seen),
            ("unseen_in_train", ~seen),
        ):
            row[label] = {
                "rows": int(mask.sum()),
                "positives": int(y[mask].sum()),
                "correct": int((predictions[mask] == y[mask]).sum()),
                "accuracy": float((predictions[mask] == y[mask]).mean()),
            }
        validation.append(row)
    payload = {
        "definition": "Exact equality of all 21 numeric features; no rounding or approximate matching. Labels excluded from grouping.",
        "scope": "All split labels inspected for data quality; saved validation predictions analyzed; no test model predictions or API calls.",
        "source_sha256": manifest["source_sha256"],
        "source_and_split_integrity_passed": True,
        "counts": counts,
        "overlaps": overlaps,
        "validation_diagnostics": validation,
    }
    group_export = groups.join(data.groupby("feature_group")[features].first())
    group_export.to_csv(output / "feature_groups.csv")
    data[["source_row", "split", "split_row", "feature_group", "defects"]].to_csv(
        output / "row_groups.csv", index=False
    )
    group_export[group_export.conflicting_labels].to_csv(output / "conflicting_groups.csv")
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
