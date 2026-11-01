from types import SimpleNamespace as NS


class FakeClient:
    """A scripted provider: no network and no API key."""

    def __init__(self, outputs=(), prompt_tokens=100, output_tokens=50):
        self.outputs = iter(outputs)
        self.prompt_tokens, self.output_tokens = prompt_tokens, output_tokens
        self.requests, self.count_requests = [], []
        self.responses = NS(input_tokens=NS(count=self.count), create=self.create)

    def count(self, **request):
        self.count_requests.append(request)
        return NS(input_tokens=self.prompt_tokens)

    def create(self, **request):
        self.requests.append(request)
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        if not isinstance(output, str):
            return output
        return NS(
            status="completed",
            id=f"fake-{len(self.requests)}",
            output_text=output,
            output=[],
            usage=NS(
                input_tokens=self.prompt_tokens,
                output_tokens=min(self.output_tokens, request["max_output_tokens"]),
            ),
        )
