"""Strict input+output token cap on MetaGPT's Anthropic provider, the same accounting as the AIDE runs.

Every SELA model call (insight proposal, instruction rewriting, planning, code,
reflection, score extraction) goes through AnthropicLLM. This replaces its
completion methods with one non-streaming path that: counts the prompt first,
reserves output within the remaining budget (at most 4,096 tokens), charges the
provider-reported usage including cached input, writes every call to a ledger,
and stops the run with BudgetStop when the next call cannot fit. SDK retries are
zero; a transport error aborts the run (no fresh-budget retry), as in midterm_v1.
"""

import json
import os
import time

from baselines.common.budget import BudgetStop, TokenBudget


class RunAbort(BaseException):
    """Unrecoverable provider/accounting failure. BaseException so SELA's retry loops cannot swallow it."""


def install(budget: TokenBudget, ledger_path, output_limit=4096, client_factory=None):
    from metagpt.provider.anthropic_api import AnthropicLLM

    if client_factory is None:
        from anthropic import AsyncAnthropic

        def client_factory():
            return AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=0, timeout=120.0)

    original_init = AnthropicLLM.__init__

    def init(self, config):
        original_init(self, config)
        self.aclient = client_factory()  # key from the environment only; zero SDK retries

    def log():
        ledger_path.write_text("".join(json.dumps(e) + "\n" for e in budget.events))

    async def capped(self, messages, timeout=None):
        kwargs = self._const_kwargs(messages, stream=False)
        kwargs.pop("stream", None)
        kwargs.pop("thinking", None)
        count = {k: kwargs[k] for k in ("model", "messages", "system") if k in kwargs}
        preflight = (await self.aclient.messages.count_tokens(**count)).input_tokens
        requested = min(output_limit, kwargs.get("max_tokens") or output_limit)
        allowed = budget.reserve(preflight, requested)  # raises BudgetStop when it cannot fit
        kwargs["max_tokens"] = allowed
        event = {"provider": "anthropic", "model": kwargs["model"], "kind": "sela",
                 "preflight_input_tokens": preflight, "max_output_tokens": allowed}
        started = time.monotonic()
        try:
            response = await self.aclient.messages.create(**kwargs)
        except Exception as exc:
            budget.record({**event, "charged_tokens": preflight + allowed, "usage_known": False,
                           "status": "transport_error", "error_type": type(exc).__name__,
                           "error_message": str(exc)[:500]})
            log()
            raise RunAbort("generation failed; reserved tokens charged conservatively; no retry") from exc
        usage = response.usage
        cached = (getattr(usage, "cache_read_input_tokens", 0) or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        total_input = usage.input_tokens + cached
        try:
            budget.record({**event, "input_tokens": usage.input_tokens, "cached_input_tokens": cached,
                           "total_input_tokens": total_input, "output_tokens": usage.output_tokens,
                           "charged_tokens": total_input + usage.output_tokens, "usage_known": True,
                           "status": response.stop_reason, "response_id": response.id,
                           "seconds": time.monotonic() - started})
        except RuntimeError as exc:
            log()
            raise RunAbort(str(exc)) from exc
        log()
        if total_input > preflight or usage.output_tokens > allowed:
            raise RunAbort("provider violated preflight count/output cap; run invalid")
        if response.stop_reason == "max_tokens" and allowed < requested:
            raise BudgetStop("allowance-limited response incomplete; usage was charged")
        self._update_costs(response.usage, self.model)
        return response

    def text_only(self, response):
        # Read only text blocks, as the AIDE backend does; Claude may put a thinking block first (amendment_sela_v2).
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")

    async def capped_text(self, messages, timeout=None):
        return self.get_choice_text(await capped(self, messages, timeout))

    AnthropicLLM.__init__ = init
    AnthropicLLM._achat_completion = capped
    AnthropicLLM._achat_completion_stream = capped_text
    AnthropicLLM.get_choice_text = text_only
