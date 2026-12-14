"""Strictly capped OpenAI Responses or Anthropic Messages transport."""

import json
import time

import jsonschema

from .budget import AgentStop, BudgetStop


class CappedBackend:
    def __init__(self, client, budget, policy, output_limit, log_path, iterations):
        self.client = client
        self.budget = budget
        self.policy = policy
        self.output_limit = output_limit
        self.log_path = log_path
        self.iterations = iterations

    def _log(self):
        self.log_path.write_text("".join(json.dumps(e) + "\n" for e in self.budget.events), encoding="utf-8")

    def __call__(self, system_message=None, user_message=None, model=None,
                 temperature=None, max_tokens=None, func_spec=None,
                 provider=None, reasoning_effort=None, **kwargs):
        from aide.backend.utils import compile_prompt_to_md

        if kwargs:
            raise ValueError(f"unsupported model settings: {sorted(kwargs)}")
        provider = provider or "openai"
        if provider not in ("openai", "anthropic"):
            raise ValueError("provider must be 'openai' or 'anthropic'")
        system_text = compile_prompt_to_md(system_message) if system_message else None
        user_text = compile_prompt_to_md(user_message) if user_message else None
        if self.policy.budget_prompt:
            budget_text = (
                f"Total token budget (input plus output): {self.budget.total}. "
                f"Spent: {self.budget.used}. Remaining before this request: {self.budget.remaining}. "
                f"Experiment attempt: {self.budget.iteration + 1}/{self.iterations}. "
                "Every code-generation, retry, and feedback call consumes this budget, including its input. "
                "Choose the scope and response length yourself to use it effectively. "
                "On code-generation calls you may return exactly BUDGET_STOP to finish now. "
                "On feedback calls complete the required review tool."
            )
            system_text = f"{budget_text}\n\n{system_text or ''}".strip()
        if func_spec is not None and provider in (None, "anthropic"):
            instruction = f"Return your answer by calling the {func_spec.name} tool exactly once."
            system_text = f"{system_text or ''}\n\n{instruction}".strip()

        if provider == "anthropic":
            # Use one user turn for system-only AIDE prompts; Anthropic requires messages.
            anthropic_system = system_text
            messages = [{"role": "user", "content": user_text}] if user_text else []
            if not messages and system_text:
                messages = [{"role": "user", "content": system_text}]
                anthropic_system = None
            tools = None
            if func_spec is not None:
                tools = [{"name": func_spec.name, "description": func_spec.description,
                          "input_schema": func_spec.json_schema}]
            count_request = {"model": model, "messages": messages}
            if anthropic_system:
                count_request["system"] = anthropic_system
            if tools:
                count_request["tools"] = tools
            prompt_tokens = self.client.messages.count_tokens(**count_request).input_tokens
        else:
            messages = []
            for role, value in (("system", system_text), ("user", user_text)):
                if value is not None:
                    messages.append({"role": role, "content": value})
            count_request = {"model": model, "input": messages}
            if func_spec is not None:
                count_request["tools"] = [func_spec.as_openai_responses_tool_dict]
                count_request["tool_choice"] = func_spec.openai_responses_tool_choice_dict
            if reasoning_effort is not None:
                count_request["reasoning"] = {"effort": reasoning_effort}
            prompt_tokens = self.client.responses.input_tokens.count(**count_request).input_tokens

        requested_limit = max_tokens or self.output_limit
        output_limit = self.budget.reserve(prompt_tokens, requested_limit)
        if provider == "anthropic":
            generation = {"model": model, "messages": messages, "max_tokens": output_limit}
            if anthropic_system:
                generation["system"] = anthropic_system
            if tools:
                generation["tools"] = tools
                # Sonnet 5.5 rejects forced tool selection; AIDE's Anthropic
                # transport uses auto plus an explicit exactly-once instruction.
                generation["tool_choice"] = {"type": "auto"}
            if temperature is not None:
                generation["temperature"] = temperature
            if reasoning_effort is not None:
                generation["output_config"] = {"effort": reasoning_effort}
        else:
            generation = {**count_request, "max_output_tokens": output_limit, "store": False}
            if temperature is not None:
                generation["temperature"] = temperature

        started = time.monotonic()
        event = {"provider": provider, "model": model,
                 "kind": "feedback" if func_spec else "code",
                 "preflight_input_tokens": prompt_tokens,
                 "max_output_tokens": output_limit}
        try:
            response = (self.client.messages.create(**generation) if provider == "anthropic"
                        else self.client.responses.create(**generation))
        except Exception as exc:
            self.budget.record({**event, "charged_tokens": prompt_tokens + output_limit,
                                "usage_known": False, "status": "transport_error",
                                "error_type": type(exc).__name__,
                                "error_message": str(exc)[:500]})
            self._log()
            raise RuntimeError("generation failed; reserved tokens charged conservatively; no retry") from exc

        usage = response.usage
        if usage is None:
            self.budget.record({**event, "charged_tokens": prompt_tokens + output_limit,
                                "usage_known": False, "status": "missing_usage"})
            self._log()
            raise RuntimeError("provider omitted usage; no further generation allowed")
        cached_input = 0
        if provider == "anthropic":
            cached_input = (getattr(usage, "cache_read_input_tokens", 0) or 0) + (
                getattr(usage, "cache_creation_input_tokens", 0) or 0)
        actual_input = usage.input_tokens + cached_input
        actual = actual_input + usage.output_tokens
        complete = response.status == "completed" if provider == "openai" else (
            response.stop_reason in ("end_turn", "tool_use"))
        response_status = response.status if provider == "openai" else response.stop_reason
        try:
            self.budget.record({**event, "input_tokens": usage.input_tokens,
                                "cached_input_tokens": cached_input,
                                "total_input_tokens": actual_input,
                                "output_tokens": usage.output_tokens,
                                "charged_tokens": actual, "usage_known": True,
                                "status": response_status, "response_id": response.id,
                                "seconds": time.monotonic() - started})
        finally:
            self._log()
        if actual_input > prompt_tokens or usage.output_tokens > output_limit:
            raise RuntimeError("provider violated preflight count/output cap; run invalid")
        if not complete:
            if output_limit < requested_limit:
                raise BudgetStop("allowance-limited response incomplete; usage was charged")
            raise ValueError(f"response incomplete: {response_status}; usage was charged")

        if func_spec is not None:
            if provider == "anthropic":
                calls = [item for item in response.content if item.type == "tool_use"]
                if len(calls) != 1 or calls[0].name != func_spec.name:
                    raise ValueError("expected one review tool call; usage was charged")
                result = calls[0].input
            else:
                calls = [item for item in response.output if item.type == "function_call"]
                if len(calls) != 1 or calls[0].name != func_spec.name:
                    raise ValueError("expected one review tool call; usage was charged")
                result = json.loads(calls[0].arguments)
            jsonschema.validate(result, func_spec.json_schema)
            return result
        response_text = ("".join(block.text for block in response.content if block.type == "text")
                         if provider == "anthropic" else response.output_text)
        if self.policy.budget_prompt and response_text.strip() == "BUDGET_STOP":
            raise AgentStop("agent chose to stop")
        if not response_text:
            raise ValueError("empty response; usage was charged")
        return response_text
