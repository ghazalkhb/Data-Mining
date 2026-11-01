from baselines.aide_capped import AIDECapped


class BudgetAware(AIDECapped):
    """Global cap, with remaining-budget information at every model decision.

    No iteration allocator or extra planning call. The LLM chooses solution
    scope, response length, and whether to stop; upstream chooses search nodes.
    """

    name = "budget_aware"
    budget_prompt = True
