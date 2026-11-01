"""Exercise the actual Anthropic adapter without credentials or network calls."""

from types import SimpleNamespace as NS

import pytest

from baselines.aide_capped import AIDECapped
from baselines.common.backend import CappedBackend
from baselines.common.budget import TokenBudget
from baselines.common.upstream import load_upstream


class Messages:
    def __init__(self, response):
        self.response = response
        self.counts, self.generations = [], []

    def count_tokens(self, **kwargs):
        self.counts.append(kwargs)
        return NS(input_tokens=100)

    def create(self, **kwargs):
        self.generations.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def backend(tmp_path, response):
    load_upstream()
    messages = Messages(response)
    transport = CappedBackend(
        NS(messages=messages),
        TokenBudget(150),
        AIDECapped(),
        4096,
        tmp_path / "tokens.jsonl",
        10,
    )
    return transport, messages


def test_anthropic_preflight_caps_generation_and_counts_input_plus_output(tmp_path):
    response = NS(
        id="offline-code",
        stop_reason="end_turn",
        content=[NS(type="text", text="hello")],
        usage=NS(input_tokens=100, output_tokens=20),
    )
    transport, messages = backend(tmp_path, response)
    assert (
        transport(system_message="task", model="offline-model", provider="anthropic")
        == "hello"
    )
    assert messages.generations[0]["max_tokens"] == 50
    for key, value in messages.counts[0].items():
        assert messages.generations[0][key] == value
    assert transport.budget.used == 120
    assert transport.budget.events[0]["usage_known"]


def test_anthropic_review_schema_and_auto_tool_choice_are_exercised(tmp_path):
    load_upstream()
    from aide.agent import review_func_spec

    review = {
        "is_bug": False,
        "summary": "offline",
        "metric": 0.8,
        "lower_is_better": False,
    }
    response = NS(
        id="offline-review",
        stop_reason="tool_use",
        content=[NS(type="tool_use", name=review_func_spec.name, input=review)],
        usage=NS(input_tokens=100, output_tokens=20),
    )
    transport, messages = backend(tmp_path, response)
    assert (
        transport(
            system_message="review",
            model="offline-model",
            provider="anthropic",
            func_spec=review_func_spec,
        )
        == review
    )
    assert messages.generations[0]["tool_choice"] == {"type": "auto"}
    assert messages.counts[0]["tools"] == messages.generations[0]["tools"]
    assert transport.budget.used == 120


def test_anthropic_lost_reply_is_reserved_and_not_retried(tmp_path):
    transport, messages = backend(tmp_path, TimeoutError("offline timeout"))
    with pytest.raises(RuntimeError, match="conservatively"):
        transport(system_message="task", model="offline-model", provider="anthropic")
    assert len(messages.generations) == 1
    assert transport.budget.used == 150
    assert not transport.budget.events[0]["usage_known"]
