"""Install locked dependencies in a fresh isolated project and reproduce local checks."""

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


NETWORK_GUARD = """import json
import os
import sys

def guard(event, args):
    if event == "socket.connect":
        address = args[1]
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            with open(os.environ["CLEAN_REPRO_NETWORK_LOG"], "a") as stream:
                stream.write(json.dumps({"event": event, "address": str(address)}) + "\\n")
            raise PermissionError("External network disabled during offline reproduction")

sys.addaudithook(guard)
"""


def main(output):
    if output.exists():
        raise FileExistsError(f"Use a fresh report directory: {output}")
    output.mkdir(parents=True)
    scratch = Path(tempfile.mkdtemp(prefix="data-mining-clean-repro-"))
    project, cache, guard = (
        scratch / "project",
        scratch / "uv-cache",
        scratch / "network-guard",
    )
    project.mkdir()
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(NETWORK_GUARD)
    inventory = json.loads((ROOT / "protocols/midterm_v1/checksums.json").read_text())
    files = set(inventory["external_files"]) | set(inventory["frozen_files"])
    files |= {
        "protocols/midterm_v1/checksums.json",
        "protocols/midterm_v1/checksums.sha256",
        "README.md",
        "baselines/README.md",
    }
    files |= {str(p.relative_to(ROOT)) for p in (ROOT / "scripts").rglob("*.py")}
    for result in (ROOT / "runs/all_baselines_anthropic_50k_v2/evaluation").glob(
        "*/*/seed42/result.json"
    ):
        files |= {
            str(p.relative_to(ROOT))
            for p in result.parent.iterdir()
            if p.is_file() and p.suffix in (".json", ".jsonl", ".py")
        }
        task, policy = result.parent.parent.parent.name, result.parent.parent.name
        files.add(
            f"reports/selected_solution_audit/{task}/{policy}/original/validation_predictions.npy"
        )
    staged = {}
    for name in sorted(files):
        source, target = ROOT / name, project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if digest(source) != digest(target):
            raise RuntimeError(f"Staging checksum mismatch: {name}")
        staged[name] = digest(target)
    write_json(output / "staged_files.json", staged)
    if (project / ".venv").exists() or cache.exists():
        raise RuntimeError(
            "Expected absent virtual environment and empty dedicated package cache"
        )
    env = os.environ.copy()
    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "UV_PROJECT_ENVIRONMENT",
    ):
        env.pop(name, None)
    env.update(
        UV_CACHE_DIR=str(cache), UV_NO_CONFIG="true", UV_PYTHON=sys._base_executable
    )
    summary = {
        "scope": "Fresh project copy, venv and uv package cache on the same macOS host and Python base interpreter; not a fresh OS/container",
        "scratch_root": str(scratch),
        "project_root": str(project),
        "package_cache": str(cache),
        "provider_credentials_removed": True,
        "original_venv_copied": False,
        "staged_files": len(staged),
        "steps": [],
        "status": "running",
        "paid_api_calls": 0,
    }

    def step(name, command, offline=False, allow_failure=False):
        print(f"START {name}", flush=True)
        child_env = env.copy()
        if offline:
            child_env.update(
                PYTHONPATH=str(guard),
                CLEAN_REPRO_NETWORK_LOG=str(output / "blocked_network.jsonl"),
                UV_OFFLINE="true",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
        started = time.monotonic()
        with (
            (output / f"{name}.stdout.txt").open("w") as stdout,
            (output / f"{name}.stderr.txt").open("w") as stderr,
        ):
            result = subprocess.run(
                command,
                cwd=project,
                env=child_env,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=900,
            )
        row = {
            "name": name,
            "command": command,
            "offline": offline,
            "exit_code": result.returncode,
            "seconds": time.monotonic() - started,
        }
        summary["steps"].append(row)
        write_json(output / "summary.json", summary)
        print(f"DONE {name}: exit={result.returncode}", flush=True)
        if result.returncode and not allow_failure:
            raise RuntimeError(f"Clean-environment step failed: {name}; see {output}")
        return result.returncode

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found")
    try:
        step("install", [uv, "sync", "--frozen", "--group", "dev"])
        step("lock_check", [uv, "lock", "--check", "--offline"], offline=True)
        probe = (
            "import json,sys,site; from pathlib import Path; import numpy,pandas,scipy,sklearn,anthropic,openai; "
            "p=Path('.').resolve(); assert Path(sys.prefix).resolve()==p/'.venv'; "
            "assert not site.ENABLE_USER_SITE; "
            "assert all('Data Minig/.venv' not in x for x in sys.path); "
            "print(json.dumps({'prefix':sys.prefix,'python':sys.version,'user_site_enabled':site.ENABLE_USER_SITE,"
            "'numpy':numpy.__version__,'pandas':pandas.__version__,'scipy':scipy.__version__,"
            "'scikit_learn':sklearn.__version__,'anthropic':anthropic.__version__,'openai':openai.__version__},indent=2))"
        )
        step(
            "environment",
            [uv, "run", "--frozen", "--no-sync", "python", "-c", probe],
            offline=True,
        )
        test_exit = step(
            "tests",
            [
                uv,
                "run",
                "--frozen",
                "--no-sync",
                "python",
                "-m",
                "pytest",
                "-q",
                "baselines/tests",
                "scripts/tests",
            ],
            offline=True,
            allow_failure=True,
        )
        if test_exit:
            original_log = (output / "tests.stdout.txt").read_text()
            if (
                "KeyError: 'provider'" not in original_log
                or "1 failed, 62 passed" not in original_log
            ):
                raise RuntimeError(
                    "Unexpected original-suite failure; review retained logs"
                )
            original_test = project / "baselines/tests/test_selection.py"
            old = original_test.read_text()
            marker = '        "model": "fake",\n'
            if old.count(marker) != 1:
                raise RuntimeError(
                    "Cannot safely construct provider-fixture correction"
                )
            corrected = old.replace(marker, marker + '        "provider": "openai",\n')
            corrected_test = output / "test_selection_provider_corrected.py"
            corrected_test.write_text(corrected)
            (output / "fixture_correction.patch").write_text(
                "".join(
                    difflib.unified_diff(
                        old.splitlines(keepends=True),
                        corrected.splitlines(keepends=True),
                        fromfile="baselines/tests/test_selection.py",
                        tofile="test_selection_provider_corrected.py",
                    )
                )
            )
            summary["test_fixture_caveat"] = {
                "original_suite": "62 passed, 1 failed: missing provider in synthetic test configuration",
                "correction": "Add provider=openai to the synthetic signature; same three selection tests, no production changes",
                "corrected_copy": str(corrected_test),
                "corrected_copy_sha256": digest(corrected_test),
                "original_pinned_test_unchanged": digest(original_test)
                == staged["baselines/tests/test_selection.py"],
            }
            step(
                "tests_with_fixture_correction",
                [
                    uv,
                    "run",
                    "--frozen",
                    "--no-sync",
                    "python",
                    "-m",
                    "pytest",
                    "-q",
                    "-c",
                    "pyproject.toml",
                    "baselines/tests",
                    "scripts/tests",
                    "--ignore=baselines/tests/test_selection.py",
                    str(corrected_test),
                ],
                offline=True,
            )
        step(
            "protocol",
            [
                uv,
                "run",
                "--frozen",
                "--no-sync",
                "python",
                "scripts/freeze_experiment_protocol.py",
                "verify",
            ],
            offline=True,
        )
        step(
            "prepare",
            [
                uv,
                "run",
                "--frozen",
                "--no-sync",
                "python",
                "-m",
                "baselines",
                "prepare",
                "--data-dir",
                "Data",
                "--output",
                "prepared_data/clean_reprepared",
                "--seed",
                "42",
            ],
            offline=True,
        )
        for task in ("california_housing", "credit_g", "kc1"):
            for name in ("manifest.json", "train.csv", "validation.csv", "test.csv"):
                if digest(
                    project / "prepared_data/clean_reprepared" / task / name
                ) != digest(ROOT / "prepared_data" / task / name):
                    raise RuntimeError(f"Fresh data preparation differs: {task}/{name}")
        summary["fresh_data_preparation_matches_all_original_splits"] = True
        step(
            "local_reproduction",
            [
                uv,
                "run",
                "--frozen",
                "--no-sync",
                "python",
                "scripts/evaluate_original_test_splits.py",
                "--run-root",
                "runs/clean_environment_test_reproduction",
                "--report-root",
                "reports/clean_environment_test_reproduction",
            ],
            offline=True,
        )
        expected = json.loads(
            (ROOT / "reports/original_test_evaluation_v1/results.json").read_text()
        )
        actual = json.loads(
            (
                project / "reports/clean_environment_test_reproduction/results.json"
            ).read_text()
        )
        import numpy as np

        comparisons = []
        for original, replay in zip(
            expected["results"], actual["results"], strict=True
        ):
            task, policy = original["task"], original["baseline"]
            if (task, policy) != (replay["task"], replay["baseline"]) or replay[
                "status"
            ] != "completed":
                raise RuntimeError(
                    "Incomplete or reordered clean-environment reproduction"
                )
            for split in ("validation", "test"):
                source = (
                    ROOT
                    / "runs/original_test_evaluation_v1"
                    / task
                    / policy
                    / f"{split}_predictions.npy"
                )
                target = (
                    project
                    / "runs/clean_environment_test_reproduction"
                    / task
                    / policy
                    / f"{split}_predictions.npy"
                )
                a, b = (
                    np.load(source, allow_pickle=False),
                    np.load(target, allow_pickle=False),
                )
                same = (
                    bool(np.allclose(a, b, rtol=1e-10, atol=1e-10))
                    if task == "california_housing"
                    else bool(np.array_equal(a, b))
                )
                if not same:
                    raise RuntimeError(
                        f"Prediction mismatch after clean install: {task}/{policy}/{split}"
                    )
                comparisons.append(
                    {"task": task, "policy": policy, "split": split, "matches": True}
                )
        summary["prediction_comparisons"] = comparisons
        summary["all_12_selected_programs_reproduced"] = True
        network_log = output / "blocked_network.jsonl"
        summary["blocked_external_network_attempts"] = (
            len(network_log.read_text().splitlines()) if network_log.exists() else 0
        )
        if summary["blocked_external_network_attempts"]:
            raise RuntimeError(
                "External network was attempted during offline reproduction"
            )
        summary["status"] = "passed_with_test_fixture_caveat" if test_exit else "passed"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "summary.json", summary)
    print(f"REPORT {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-root",
        type=Path,
        default=ROOT / "reports/accounting_reproducibility_v1/clean_environment",
    )
    args = parser.parse_args()
    main(args.report_root.resolve())
