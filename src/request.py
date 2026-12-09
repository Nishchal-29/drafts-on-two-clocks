
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class RequestState:

    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int

    # Prefill state
    prefill_offset: int = 0

    # Decode state
    emitted_count: int = 0
    last_token: torch.Tensor | None = None

    # Request-owned dynamic KV cache
    past_key_values: Any = None

    @property
    def prefill_done(self):
        return self.prefill_offset == len(self.prompt_ids)

    @property
    def is_finished(self):
        return self.emitted_count == self.output_tokens

    @property
    def remaining_prefill(self):
        return len(self.prompt_ids) - self.prefill_offset

    @property
    def remaining_output(self):
        return self.output_tokens - self.emitted_count
