from __future__ import annotations
from typing import TYPE_CHECKING, Callable, Protocol, TypedDict

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


# Frozen qualified F.12 execution plan. No research/evidence I/O in adapter.
from src.execution.f12_frozen_config import OPTIMIZED as OPTIMIZED_ENGINE, ABLATION as ABLATION_ENGINE, OPTIONS as OPTIMIZED_OPTIONS


def make_engine(context, variant):
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unknown variant: {variant}")
    from src.execution.f12_runtime import make_frozen_engine
    return make_frozen_engine(context, OPTIMIZED_ENGINE if variant == "optimized" else ABLATION_ENGINE)
