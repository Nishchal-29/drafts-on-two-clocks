from src.baseline import BaselineEngine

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

def make_engine(
    context: Context,
    variant: Literal["optimized", "ablation"]
) -> Engine:

    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unknown variant: {variant}")

    return BaselineEngine(context)
