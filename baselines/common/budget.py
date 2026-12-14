"""Serial, fail-closed accounting for input PLUS output tokens."""

from dataclasses import dataclass, field


class BudgetStop(BaseException):
    """Not an Exception: upstream retry/fallback handlers must not swallow caps."""


class AgentStop(BaseException):
    """The budget-aware agent explicitly elected to stop."""


@dataclass
class TokenBudget:
    total: int
    used: int = 0
    ceiling: int = 0
    iteration: int = -1
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if type(self.total) is not int or self.total <= 0:
            raise ValueError("total token budget must be a positive integer")
        self.ceiling = self.total

    @property
    def remaining(self):
        return self.total - self.used

    @property
    def available(self):
        return max(0, min(self.total, self.ceiling) - self.used)

    def activate(self, iteration: int, ceiling: int):
        if not 0 <= ceiling <= self.total:
            raise ValueError("invalid cumulative ceiling")
        self.iteration, self.ceiling = iteration, ceiling

    def reserve(self, input_tokens: int, output_limit: int) -> int:
        if input_tokens < 0 or output_limit <= 0:
            raise ValueError("invalid token counts")
        allowed = min(output_limit, self.available - input_tokens)
        if allowed < 1:
            raise BudgetStop("current allowance cannot fit the prompt plus output")
        return allowed

    def record(self, event: dict):
        charged = event["charged_tokens"]
        if charged < 0:
            raise ValueError("negative usage")
        self.used += charged
        self.events.append(
            {"iteration": self.iteration, **event, "cumulative_tokens": self.used}
        )
        if self.used > min(self.total, self.ceiling):
            # A provider contract violation is surfaced; never silently label it capped.
            raise RuntimeError("provider usage exceeded its preflight reservation")
