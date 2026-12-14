class AIDECapped:
    """Unchanged upstream search/feedback, with only an external global cap."""

    name = "aide_capped"
    budget_prompt = False

    def ceiling(self, iteration, total, iterations):
        return total
