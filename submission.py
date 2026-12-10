from src.static_engine import make_v1, make_v2

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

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

def make_engine(context, variant):
    if variant == "optimized":
        return make_v2(context)

    if variant == "ablation":
        return make_v1(context)

    raise ValueError(
        f"Unknown variant: {variant}"
    )