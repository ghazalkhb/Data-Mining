class ZebraAllocation:
    """ZEBRA mapped onto AIDE: the explore/refine split is fixed once before execution.

    The split acts through AIDE's number of drafts (set in the run config). The
    agent's token ceiling is the run budget minus the counted controller call,
    available as one pool, because ZEBRA allocates per phase rather than per step.
    """

    name = "zebra"
    budget_prompt = False

    def __init__(self, agent_budget):
        if type(agent_budget) is not int or agent_budget <= 0:
            raise ValueError("agent budget must be a positive integer")
        self.agent_budget = agent_budget

    def ceiling(self, iteration, total, iterations):
        if self.agent_budget > total:
            raise ValueError("agent budget exceeds the run budget")
        return self.agent_budget
