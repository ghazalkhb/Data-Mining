"""One upstream agent, interpreter and task protocol for all allocation policies."""

import hashlib
import json
import random
import shutil
from contextlib import contextmanager
from pathlib import Path

from .backend import CappedBackend
from .budget import AgentStop, BudgetStop, TokenBudget
from .data import task_description
from .upstream import load_upstream


@contextmanager
def intercept_queries(transport):
    import aide.agent
    import aide.backend

    # Agent imported query by value; replace both public entry points and restore.
    original_agent, original_backend = aide.agent.query, aide.backend.query
    aide.agent.query = aide.backend.query = transport
    try:
        yield
    finally:
        aide.agent.query, aide.backend.query = original_agent, original_backend


def experiment_signature(config):
    keys = ("total_tokens", "iterations", "model", "provider", "output_limit", "timeout", "search")
    return {key: config[key] for key in keys}


def run(config, task_dir, policy, output_dir, seed=42, client=None, role="evaluation"):
    upstream = load_upstream()
    import numpy as np
    from aide.agent import Agent
    from aide.interpreter import Interpreter
    from aide.journal import Journal
    from aide.utils.config import _load_cfg

    for key in ("total_tokens", "iterations", "output_limit", "timeout"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    task_dir, output_dir = Path(task_dir).resolve(), Path(output_dir).resolve()
    manifest = json.loads((task_dir / "manifest.json").read_text())
    output_dir.mkdir(parents=True, exist_ok=False)
    workspace = output_dir / "workspace"
    (workspace / "input").mkdir(parents=True)
    (workspace / "working").mkdir()
    for name in ("train.csv", "validation.csv"):
        shutil.copyfile(task_dir / name, workspace / "input" / name)
    # The withheld test file is deliberately never copied into the agent workspace.
    random.seed(seed)
    np.random.seed(seed)
    cfg = _load_cfg(use_cli_args=False)
    cfg.workspace_dir = workspace
    cfg.exec.timeout = config["timeout"]
    cfg.agent.steps = config["iterations"]
    cfg.agent.k_fold_validation = 1
    cfg.agent.expose_prediction = True
    cfg.agent.metric_maximize = manifest["maximize"]
    for key, value in config["search"].items():
        cfg.agent.search[key] = value
    provider = config.get("provider", "openai")
    for stage in (cfg.agent.code, cfg.agent.feedback):
        stage.model = config["model"]
        stage.provider = provider
        stage.temp = None
        stage.max_tokens = config["output_limit"]
        stage.reasoning_effort = None
    journal = Journal(metric_maximize=manifest["maximize"])

    # Correct upstream's list of assumed installed packages for this minimal env.
    # Search policy, generation prompts, execution review and journal stay upstream.
    class EnvironmentAgent(Agent):
        @property
        def _prompt_environment(self):
            return {
                "Installed Packages": "numpy, pandas, scipy, scikit-learn; Python standard library."
            }

    agent = EnvironmentAgent(task_description(manifest, seed), cfg, journal)
    interpreter = Interpreter(workspace, timeout=config["timeout"])
    budget = TokenBudget(config["total_tokens"])
    if client is None:
        if provider == "anthropic":
            from anthropic import Anthropic

            client = Anthropic(max_retries=0, timeout=120.0)
        elif provider == "openai":
            from openai import OpenAI

            client = OpenAI(max_retries=0, timeout=120.0)
        else:
            raise ValueError("provider must be 'openai' or 'anthropic'")
    transport = CappedBackend(
        client,
        budget,
        policy,
        config["output_limit"],
        output_dir / "tokens.jsonl",
        config["iterations"],
    )
    attempts = []
    status, error = "iteration_limit", None
    partial = {}

    def execute(code, reset_session):
        partial["code"] = code
        result = interpreter.run(code, reset_session)
        partial["execution"] = result.to_dict()
        return result

    def save():
        nodes = [
            {
                "id": n.id,
                "parent": n.parent.id if n.parent else None,
                "stage": n.stage_name,
                "code": n.code,
                "plan": n.plan,
                "analysis": n.analysis,
                "metric": n.metric.value,
                "is_buggy": n.is_buggy,
                "execution_output": n.term_out,
            }
            for n in journal.nodes
        ]
        (output_dir / "journal.json").write_text(json.dumps(nodes, indent=2) + "\n")
        (output_dir / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")

    try:
        with intercept_queries(transport):
            for iteration in range(config["iterations"]):
                budget.activate(
                    iteration,
                    policy.ceiling(iteration, budget.total, config["iterations"]),
                )
                start_used = budget.used
                partial = {}
                children_before = {node: set(node.children) for node in journal.nodes}
                attempt = {
                    "iteration": iteration,
                    "cumulative_allowance": budget.ceiling,
                }
                try:
                    agent.step(execute)
                    attempt["status"] = "completed"
                except BudgetStop as exc:
                    attempt.update(
                        status="allowance_exhausted", reason=str(exc), partial=partial
                    )
                    if policy.name in ("aide_capped", "budget_aware"):
                        status = "budget_exhausted"
                except AgentStop as exc:
                    status = "agent_stopped"
                    attempt.update(status=status, reason=str(exc), partial=partial)
                except Exception as exc:
                    attempt.update(
                        status="error",
                        reason=f"{type(exc).__name__}: {exc}",
                        partial=partial,
                    )
                    raise
                finally:
                    # AIDE attaches new nodes to parents before feedback. Remove
                    # aborted children so a partial attempt cannot alter later search.
                    completed = set(journal.nodes)
                    for node, previous in children_before.items():
                        node.children = previous | (node.children & completed)
                    attempt["tokens_used"] = budget.used - start_used
                    attempts.append(attempt)
                    save()
                if status in ("budget_exhausted", "agent_stopped"):
                    break
    except Exception as exc:  # noqa: BLE001 -- persist failed runs for experiment auditing
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        interpreter.cleanup_session()
        save()
    best = journal.get_best_node() if journal.good_nodes else None
    if best:
        (output_dir / "best_solution.py").write_text(best.code)
    result = {
        "baseline": policy.name,
        "task": manifest["name"],
        "role": role,
        "seed": seed,
        "status": status,
        "error": error,
        "metric": manifest["metric"],
        "maximize": manifest["maximize"],
        "best_validation_metric": best.metric.value if best else None,
        "completed_iterations": len(journal.nodes),
        "attempted_iterations": len(attempts),
        "tokens_used": budget.used,
        "total_tokens": budget.total,
        "usage_exact": all(e["usage_known"] for e in budget.events),
        "within_budget": budget.used <= budget.total,
        "experiment": experiment_signature(config),
        "weights": getattr(policy, "weights", None),
        "upstream_commit": upstream["commit"],
        "source_sha256": manifest["source_sha256"],
        "split_manifest_sha256": hashlib.sha256(
            (task_dir / "manifest.json").read_bytes()
        ).hexdigest(),
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return result
