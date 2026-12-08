"""Offline conformance checks for amendment budget100k_v1 (no model calls).

Shared by the B5/B6 entry point (``python -m baselines.budget100k``) and the
SELA entry point (``python -m sela_baseline.budget100k``).
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AMENDMENT = ROOT / "protocols/amendment_budget100k_v1"
CONFIG = AMENDMENT / "agent_config.json"
FROZEN_CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
BUDGET = 100_000
TASKS = ("california_housing", "credit_g", "kc1")
SPLITS = ("manifest.json", "train.csv", "validation.csv", "test.csv")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_errors():
    """The amendment config must equal midterm_v1 except total_tokens = 100,000."""
    config = json.loads(CONFIG.read_text())
    frozen = json.loads(FROZEN_CONFIG.read_text())
    errors = []
    if config.get("total_tokens") != BUDGET:
        errors.append(f"total_tokens is {config.get('total_tokens')}, expected {BUDGET}")
    rest = {k: v for k, v in config.items() if k != "total_tokens"}
    frozen_rest = {k: v for k, v in frozen.items() if k != "total_tokens"}
    if rest != frozen_rest:
        errors.append("agent_config.json differs from midterm_v1 in more than total_tokens")
    return errors


def load_config():
    errors = config_errors()
    if errors:
        raise SystemExit("Config check failed:\n" + "\n".join(errors))
    return json.loads(CONFIG.read_text())


def check(data_root):
    """Fail closed if the amendment, reused code, config or splits have drifted."""
    errors = []
    checksums = AMENDMENT / "checksums.json"
    if not checksums.exists():
        errors.append("amendment checksums missing")
    else:
        for name, digest in json.loads(checksums.read_text())["files"].items():
            path = ROOT / name
            if not path.exists():
                errors.append(f"missing: {name}")
            elif sha256(path) != digest:
                errors.append(f"changed: {name}")
    errors += config_errors()
    v1 = json.loads((ROOT / "protocols/midterm_v1/checksums.json").read_text())["external_files"]
    for task in TASKS:
        for split in SPLITS:
            expected = v1[f"prepared_data/{task}/{split}"]
            expected = expected if isinstance(expected, str) else expected["sha256"]
            path = Path(data_root) / task / split
            if not path.exists() or sha256(path) != expected:
                errors.append(f"split missing or differs from midterm_v1: {path}")
    if errors:
        raise SystemExit("Conformance check failed:\n" + "\n".join(errors))
    return {"status": "ok", "amendment": "budget100k_v1", "total_tokens": BUDGET, "tasks": list(TASKS)}
