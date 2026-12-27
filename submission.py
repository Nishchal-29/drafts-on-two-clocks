from __future__ import annotations
from types import MappingProxyType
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


# Frozen Phase D.4.3 configuration, validated on the pinned T4. Experimental
# variants remain in phase_d_tools.py; the judge adapter never selects a
# policy from workload labels, fixture IDs, or benchmark results.
OPTIMIZED_ENGINE = "phase-d43-cooldown"
ABLATION_ENGINE = "phase-c-graph"
OPTIMIZED_OPTIONS = MappingProxyType({
    "max_draft": 4,
    "min_batch_drafts": 2,
    "logit_margin": 0.125,
    "guard_scope": "verify",
    "guard_fallback": "q1-serial",
    "graph_min_batch": None,  # Q=5 graph disabled; Q=1 graph still enabled.
    "min_draft_coverage": 0.35,
})


def make_engine(context, variant):
    if variant == "optimized":
        from src.phase_d import make_phase_d
        return make_phase_d(context, OPTIMIZED_ENGINE, **OPTIMIZED_OPTIONS)

    if variant == "ablation":
        from src.phase_b_and_c import make_simple
        return make_simple(context, ABLATION_ENGINE)

    raise ValueError(
        f"Unknown variant: {variant}"
    )
