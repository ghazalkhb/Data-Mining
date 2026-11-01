class EqualAllocation:
    """B/N per iteration; unused entitlement carries forward, never backward.

    Integer remainders go to the earliest iterations. The final unused balance
    expires. Skipped/incomplete attempts still consume their actual tokens.
    """

    name = "equal_allocation"
    budget_prompt = False

    def ceiling(self, iteration, total, iterations):
        base, remainder = divmod(total, iterations)
        return base * (iteration + 1) + min(iteration + 1, remainder)
