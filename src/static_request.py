from dataclasses import dataclass, field
import torch

@dataclass
class StaticRequestState:

    request_id: str
    arrival_ms: float

    prompt_ids: list[int]
    output_tokens: int

    kv_slot_id: int = -1

    prefill_offset: int = 0
    emitted_count: int = 0

    last_token: torch.Tensor | None = None
    prompt_tensor: torch.Tensor | None = None
    # Host-side committed history; never contains unverified draft tokens.
    output_ids: list[int] = field(default_factory=list)
    # Lazy, request-owned serial target state, created only on a risky logit
    # decision. Never shared between requests or across replays.
    reference_cache: object | None = None
    reference_token: torch.Tensor | None = None
    reference_count: int = 0
    # True while the retained KV contains any eager Q>1 verification state.
    # Includes rows with K=0 in a padded batch, not just accepted drafts.
    speculative_kv: bool = False

    @property
    def prefill_done(self):

        return (
            self.prefill_offset
            == len(self.prompt_ids)
        )

    @property
    def is_finished(self):

        return (
            self.emitted_count
            == self.output_tokens
        )

    @property
    def remaining_prefill(self):

        return (
            len(self.prompt_ids)
            - self.prefill_offset
        )

    @property
    def remaining_output(self):

        return (
            self.output_tokens
            - self.emitted_count
        )
