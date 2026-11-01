"""Choose a schedule by average within-development-task rank, then freeze it."""

import hashlib
import json
import math
from pathlib import Path

from .policy import FixedSchedule


def freeze(result_paths, output_path):
    records = []
    for path in result_paths:
        record = json.loads(Path(path).read_text())
        if record["role"] != "development" or record["baseline"] != "fixed_schedule":
            raise ValueError("selection accepts only fixed-schedule development runs")
        if (
            record["status"] == "error"
            or not record["usage_exact"]
            or not record["within_budget"]
        ):
            raise ValueError(f"invalid development run: {path}")
        records.append((str(path), record))
    if not records:
        raise ValueError("no development results provided")
    signature = records[0][1]["experiment"]
    if any(r["experiment"] != signature for _, r in records):
        raise ValueError(
            "all development runs must use the same experiment configuration"
        )
    groups, candidates = {}, {}
    sources = set()
    for path, r in records:
        weights = r["weights"]
        FixedSchedule(weights).ceiling(0, r["total_tokens"], signature["iterations"])
        key = json.dumps(weights)
        candidates[key] = weights
        unit = (r["source_sha256"], r["split_manifest_sha256"], r["seed"])
        group = groups.setdefault(unit, {})
        if key in group:
            raise ValueError("duplicate development task/seed/schedule result")
        group[key] = r
        sources.add(r["source_sha256"])
    if len(candidates) < 2:
        raise ValueError("compare at least two candidate schedules")
    if all(r["best_validation_metric"] is None for _, r in records):
        raise ValueError("no candidate produced a valid solution")
    scores = {key: [] for key in candidates}
    for group in groups.values():
        if set(group) != set(candidates):
            raise ValueError(
                "each candidate must cover exactly the same development tasks/seeds"
            )
        directions = {r["maximize"] for r in group.values()}
        metrics = {r["metric"] for r in group.values()}
        if len(directions) != 1 or len(metrics) != 1:
            raise ValueError("development metrics disagree")
        values = {}
        for key, r in group.items():
            value = r["best_validation_metric"]
            if value is None:
                values[key] = -math.inf
            elif not math.isfinite(value):
                raise ValueError("nonfinite metric")
            else:
                values[key] = value if r["maximize"] else -value
        for key, value in values.items():
            # Average ranks for ties. Missing solutions share worst rank.
            better = sum(v > value for v in values.values())
            tied = sum(v == value for v in values.values())
            scores[key].append(1 + better + (tied - 1) / 2)
    mean_ranks = {key: sum(values) / len(values) for key, values in scores.items()}
    winner = min(mean_ranks, key=lambda key: (mean_ranks[key], key))
    artifact = {
        "schema_version": 1,
        "weights": candidates[winner],
        "experiment": signature,
        "selection_rule": "lowest mean within-task/seed rank; lexical weights break ties",
        "mean_ranks": mean_ranks,
        "development_source_sha256": sorted(sources),
        "evidence": [
            {"path": p, "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
            for p, _ in records
        ],
    }
    with Path(output_path).open("x") as stream:
        json.dump(artifact, stream, indent=2)
        stream.write("\n")
    return artifact


def load_frozen(path, config, task_dir):
    from baselines.common.runner import experiment_signature

    artifact = json.loads(Path(path).read_text())
    if artifact["schema_version"] != 1 or artifact[
        "experiment"
    ] != experiment_signature(config):
        raise ValueError("frozen schedule configuration does not match this experiment")
    manifest = json.loads((Path(task_dir) / "manifest.json").read_text())
    if manifest["source_sha256"] in artifact["development_source_sha256"]:
        raise ValueError(
            "evaluation dataset was used for schedule selection; choose a disjoint dataset"
        )
    policy = FixedSchedule(artifact["weights"])
    policy.ceiling(0, config["total_tokens"], config["iterations"])
    return policy
