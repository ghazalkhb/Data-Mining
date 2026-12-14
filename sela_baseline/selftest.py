"""Offline end-to-end test of the SELA adapter: real SELA/MetaGPT code, real data, fake Claude.

    .sela-venv/bin/python -m sela_baseline.selftest [--task credit_g] [--budget 50000]

No API key and no cost. The fake answers each SELA prompt type with a valid reply
(insights, instruction rewrite, plan, scikit-learn code, score extraction) and
reports token counts as len(text) / 4, so the run also shows roughly how many
rollouts fit in the budget. Checks: the cap holds, the ledger reconciles, a
solution is selected, and the test split never appears in the run folder.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]


def tokens(text):
    return max(1, len(text) // 4)


def prompt_text(request):
    parts = [request.get("system") or ""]
    for message in request["messages"]:
        content = message["content"]
        parts.append(content if isinstance(content, str) else json.dumps(content))
    return "\n".join(parts)


def solution_code(prompt):
    def find(pattern):
        return re.search(pattern, prompt).group(1).strip()

    train, dev, test = (find(r"train set \(with labels\): (\S+)"), find(r"dev set \(with labels\): (\S+)"),
                        find(r"test set \(without labels\): (\S+)"))
    out = find(r"# Output dir\s*\n\s*(\S+)")
    target = find(r"predict the target column `([^`]+)`")
    regression = "Report rmse" in prompt
    model = "HistGradientBoostingRegressor" if regression else "HistGradientBoostingClassifier"
    score = ("np.sqrt(np.mean((m.predict(prep(X)) - y) ** 2))" if regression else "np.mean(m.predict(prep(X)) == y)")
    return f"""```python
import numpy as np, pandas as pd
from sklearn.ensemble import {model}
train = pd.read_csv("{train}"); dev = pd.read_csv("{dev}"); test = pd.read_csv("{test}")
y_train = train.pop("{target}"); y_dev = dev.pop("{target}")
cols = pd.get_dummies(train).columns
def prep(X): return pd.get_dummies(X).reindex(columns=cols, fill_value=0)
m = {model}(random_state=42).fit(prep(train), y_train)
def score(X, y): return {score}
pd.DataFrame({{"target": m.predict(prep(dev))}}).to_csv("{out}/dev_predictions.csv", index=False)
pd.DataFrame({{"target": m.predict(prep(test))}}).to_csv("{out}/test_predictions.csv", index=False)
print("train score", score(train, y_train), "dev score", score(dev, y_dev))
```"""


def reply(prompt):
    if "Propose insights" in prompt:
        kinds = ["EDA", "Data Preprocessing", "Feature Engineering", "Model Training"]
        body = [{"task_type": k, "insights": [f"{k} idea {i}" for i in range(5)]} for k in kinds]
        return "```json\n" + json.dumps(body) + "\n```"
    if '"New Instruction"' in prompt:
        return '```json\n{"Original Instruction": "x", "New Instruction": "Train a gradient boosting model and save predictions."}\n```'
    if "final scores" in prompt:
        return '```json\n{"train_score": 0.9, "dev_score": 0.8, "test_score": 0.8}\n```'
    if "dependent_task_ids" in prompt and "Available Task Types" in prompt:
        steps = [("eda", "Explore the data"), ("data preprocessing", "Preprocess"), ("feature engineering", "Build features"),
                 ("model train", "Train the model and save predictions"), ("model evaluate", "Evaluate on dev")]
        plan = [{"task_id": str(i + 1), "dependent_task_ids": [str(i)] if i else [], "instruction": s, "task_type": t}
                for i, (t, s) in enumerate(steps)]
        return "```json\n" + json.dumps(plan) + "\n```"
    if "train set (with labels)" not in prompt:  # e.g. DI's "check latest data info" step
        return "```python\nprint('checked')\n```"
    return solution_code(prompt)


class FakeAsyncAnthropic:
    def __init__(self):
        self.messages = NS(count_tokens=self.count_tokens, create=self.create)

    async def count_tokens(self, **request):
        return NS(input_tokens=tokens(prompt_text(request)))

    async def create(self, **request):
        text = reply(prompt_text(request))
        out = min(tokens(text), request["max_tokens"])
        return NS(id="fake", stop_reason="end_turn" if out == tokens(text) else "max_tokens",
                  usage=NS(input_tokens=tokens(prompt_text(request)), output_tokens=out,
                           cache_read_input_tokens=0, cache_creation_input_tokens=0),
                  content=[NS(type="thinking", thinking="(fake reasoning)"), NS(type="text", text=text)])


def child(task, run_dir, budget):
    from sela_baseline import run as sela_run

    if budget:
        cfg = json.loads(sela_run.FROZEN_CONFIG.read_text())
        cfg["total_tokens"] = budget
        alt = Path(run_dir) / "frozen_config_override.json"
        alt.write_text(json.dumps(cfg))
        sela_run.FROZEN_CONFIG = alt
    print(json.dumps(sela_run.worker(task, run_dir, client_factory=FakeAsyncAnthropic), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="credit_g")
    parser.add_argument("--budget", type=int, default=0, help="0 = frozen 50,000")
    parser.add_argument("--child", type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.task, args.child, args.budget)
        return
    from sela_baseline.prepare import build
    from sela_baseline.run import PLACEHOLDER_CONFIG

    run_dir = Path(tempfile.mkdtemp(prefix="sela-selftest-")) / "seed42"
    build(ROOT / "prepared_data", run_dir, args.task)
    (run_dir / "config").mkdir()
    (run_dir / "config" / "config2.yaml").write_text(PLACEHOLDER_CONFIG.format(model="claude-sonnet-5-5", output_limit=4096))
    env = {**os.environ, "METAGPT_PROJECT_ROOT": str(run_dir), "PYTHONPATH": str(ROOT)}
    env.pop("ANTHROPIC_API_KEY", None)
    proc = subprocess.run([sys.executable, "-m", "sela_baseline.selftest", "--task", args.task, "--budget",
                           str(args.budget), "--child", str(run_dir)], cwd=run_dir, env=env,
                          capture_output=True, text=True, timeout=3000, check=False)
    (run_dir / "selftest_log.txt").write_text(proc.stdout + proc.stderr)
    result = json.loads((run_dir / "result.json").read_text())
    events = [json.loads(line) for line in (run_dir / "tokens.jsonl").read_text().splitlines() if line]
    test_rows = (ROOT / "prepared_data" / args.task / "test.csv").read_bytes()
    leaked = [str(p) for p in run_dir.rglob("*.csv") if p.read_bytes() == test_rows]
    checks = {
        "within_budget": result["tokens_used"] <= result["total_tokens"],
        "ledger_reconciles": sum(e["charged_tokens"] for e in events) == result["tokens_used"],
        "solution_selected": result["selected_node"] is not None,
        "test_split_absent": not leaked,
    }
    print(json.dumps({"run_dir": str(run_dir), "result": result, "checks": checks}, indent=2))
    if not all(checks.values()):
        raise SystemExit("selftest FAILED; see " + str(run_dir / "selftest_log.txt"))


if __name__ == "__main__":
    main()
