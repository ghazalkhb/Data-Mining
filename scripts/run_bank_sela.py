"""Bank Marketing SELA adapter using its pinned dependency environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sela_baseline.evaluate import score_task
from sela_baseline.prepare import METRIC, build
from sela_baseline.run import PLACEHOLDER_CONFIG, worker
from scripts.run_bank_marketing import DATA, TASK, write_json

METRIC[TASK] = "accuracy"
PYTHON = ROOT / ".bank-sela" / "venv" / "bin" / "python"


def bank_metrics(task, truth, values):
    if not set(values).issubset({"yes", "no"}):
        raise ValueError("SELA predictions must use the original yes/no labels")
    return {"accuracy": accuracy_score(truth, values),
            "balanced_accuracy": balanced_accuracy_score(truth, values)}


def evaluate(config, seed, folder, destination):
    if not PYTHON.is_file():
        raise RuntimeError("Bank Marketing SELA environment is missing")
    if (Path.home() / ".metagpt" / "config2.yaml").is_file():
        raise RuntimeError("Global MetaGPT config would override the experiment config")
    build(DATA.parent, folder, TASK)
    (folder / "config").mkdir()
    (folder / "config" / "config2.yaml").write_text(
        PLACEHOLDER_CONFIG.format(model=config["model"], output_limit=config["output_limit"]))
    write_json(folder / "worker_config.json", config)
    env = {**os.environ, "METAGPT_PROJECT_ROOT": str(folder), "PYTHONPATH": str(ROOT),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with (folder / "worker_log.txt").open("w") as log:
        subprocess.run([str(PYTHON), __file__, str(folder), str(seed)], cwd=folder, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=False)
    budget = config["total_tokens"]
    result = {"policy": "sela", "seed": seed, "budget": budget}
    if not (folder / "result.json").exists():
        ledger = folder / "tokens.jsonl"
        spend = sum(json.loads(line)["charged_tokens"] for line in ledger.read_text().splitlines()) if ledger.exists() else 0
        result.update(status="worker error", scoring="see worker_log.txt", tokens_used=spend)
    else:
        record = json.loads((folder / "result.json").read_text())
        result.update(status=record["status"], tokens_used=record["tokens_used"],
                      completed_iterations=record["finished_simulations"],
                      best_validation_metric=record["best_validation_metric"])
        try:
            row = score_task(TASK, folder, destination, seed=seed, budget=budget,
                             scorer=bank_metrics, replay_python=PYTHON)
            result.update(row["metrics"].get("test", {}), scoring=row["scoring"])
        except (ValueError, OSError) as error:
            result["scoring"] = f"error: {error}"
    write_json(folder / "evaluation.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    worker(TASK, folder, seed=int(sys.argv[2]),
           config=json.loads((folder / "worker_config.json").read_text()))
