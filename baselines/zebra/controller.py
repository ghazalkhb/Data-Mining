"""ZEBRA's LLM controller: one counted call that elicits per-phase utility curves.

Phases mapped onto AIDE (see protocols/amendment_zebra_v1/AMENDMENT.md):
  explore - AIDE's drafting stage: independent solutions written from scratch;
  refine  - AIDE's improve/debug stage on the best or a buggy node.

The controller call is charged in full (input + output) against the run's
50,000-token budget; the agent gets only what remains.
"""

import json
import re
import time

from baselines.common.data import task_description

from .allocation import rate, water_fill

CONTROLLER_OUTPUT_LIMIT = 1024
STEP_COST_TOKENS = 6_500  # one AIDE step (code + review); see AMENDMENT.md for its source
PHASES = ("explore", "refine")


def prompt(manifest, seed, budget):
    return (
        "You allocate a token budget between the phases of an automated ML agent (AIDE).\n\n"
        f"Task given to the agent:\n{task_description(manifest, seed)}\n"
        f"Dataset rows: {sum(len(v) for v in manifest['rows'].values()) if isinstance(manifest['rows'], dict) else manifest['rows']}.\n\n"
        f"Total agent budget: {budget} tokens (input plus output). "
        f"One agent step (write code, run it, review the result) costs about {STEP_COST_TOKENS} tokens.\n\n"
        "Phases:\n"
        "- explore: the agent writes independent candidate solutions from scratch (drafts).\n"
        "- refine: the agent improves the best candidate or fixes a failed one.\n\n"
        "For each phase estimate:\n"
        "- a: the fraction (0 < a <= 1) of achievable final quality this phase can contribute at most;\n"
        "- tokens_basic: tokens spent in this phase to reach about 50% of that potential;\n"
        "- tokens_great: tokens to reach about 90% of that potential (tokens_great > tokens_basic).\n\n"
        "Reply with only this JSON object and nothing else:\n"
        '{"explore": {"a": 0.0, "tokens_basic": 0, "tokens_great": 0}, '
        '"refine": {"a": 0.0, "tokens_basic": 0, "tokens_great": 0}}'
    )


def parse(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in controller reply")
    data = json.loads(match.group(0))
    curves = {}
    for phase in PHASES:
        item = data[phase]
        a = float(item["a"])
        basic, great = float(item["tokens_basic"]), float(item["tokens_great"])
        curves[phase] = {"a": a, "tokens_basic": basic, "tokens_great": great, "b": rate(basic, great)}
        if not 0 < a <= 1:
            raise ValueError(f"{phase}: a must be in (0, 1]")
    return curves


def elicit(client, model, manifest, seed, total_tokens, ledger_path):
    """Make the single counted controller call. Returns (curves, controller_record)."""
    text_prompt = prompt(manifest, seed, total_tokens)
    messages = [{"role": "user", "content": text_prompt}]
    preflight = client.messages.count_tokens(model=model, messages=messages).input_tokens
    output_limit = min(CONTROLLER_OUTPUT_LIMIT, total_tokens - preflight)
    if output_limit < 1:
        raise RuntimeError("controller prompt does not fit the budget")
    event = {"kind": "zebra_controller", "provider": "anthropic", "model": model,
             "preflight_input_tokens": preflight, "max_output_tokens": output_limit}
    started = time.monotonic()
    try:
        response = client.messages.create(model=model, messages=messages, max_tokens=output_limit)
    except Exception as exc:
        event.update(charged_tokens=preflight + output_limit, usage_known=False, status="transport_error",
                     error_type=type(exc).__name__, error_message=str(exc)[:500])
        ledger_path.write_text(json.dumps(event) + "\n")
        raise RuntimeError("controller call failed; reserved tokens charged conservatively; no retry") from exc
    usage = response.usage
    cached = (getattr(usage, "cache_read_input_tokens", 0) or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
    total_input = usage.input_tokens + cached
    event.update(input_tokens=usage.input_tokens, cached_input_tokens=cached, total_input_tokens=total_input,
                 output_tokens=usage.output_tokens, charged_tokens=total_input + usage.output_tokens,
                 usage_known=True, status=response.stop_reason, response_id=response.id,
                 seconds=time.monotonic() - started)
    ledger_path.write_text(json.dumps(event) + "\n")
    if total_input > preflight or usage.output_tokens > output_limit:
        raise RuntimeError("provider violated preflight count/output cap; run invalid")
    reply = "".join(block.text for block in response.content if block.type == "text")
    record = {"controller_tokens": event["charged_tokens"], "reply": reply, "fallback": False}
    try:
        curves = parse(reply)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        # Predeclared fallback: identical curves (an even split), scaled to the budget. Reported, never retried.
        basic, great = total_tokens / 4, total_tokens
        curves = {phase: {"a": 1.0, "tokens_basic": basic, "tokens_great": great, "b": rate(basic, great)}
                  for phase in PHASES}
        record.update(fallback=True, parse_error=f"{type(exc).__name__}: {exc}")
    return curves, record


def plan(curves, agent_budget, iterations):
    split = water_fill({p: (c["a"], c["b"]) for p, c in curves.items()}, agent_budget)
    drafts = max(1, min(iterations, round(split["explore"] / STEP_COST_TOKENS)))
    return {"allocation_tokens": split, "num_drafts": drafts, "step_cost_tokens": STEP_COST_TOKENS}
