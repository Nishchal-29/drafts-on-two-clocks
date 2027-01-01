"""Production ownership of the qualified F.12 bank (no evidence reads).

The judge calls the factory sequentially for warmup and timed replays. Only
compiled graphs and their reusable buffers survive a factory call. A lease
prevents a stale engine from operating on another replay's shared KV storage.
"""
from time import perf_counter
from types import SimpleNamespace

from src.execution.f12_frozen_config import (
    OPTIMIZED, ABLATION, MAX_ACTIVE, MAX_SEQ_LEN, PLAN, COSTS,
)


def _components():
    # Lazy imports: submission and contract tests need no CUDA installation.
    from src.cuda_graph_decoder import get_shared_graph_runtime, clear_shared_graph_runtimes
    from src.execution.f12_graph_bank import RuntimeBank
    from src.phase_f12 import make_phase_f12
    return get_shared_graph_runtime, clear_shared_graph_runtimes, RuntimeBank, make_phase_f12


def _signature(context):
    import torch
    model = context.target
    p = next(model.parameters())
    if (context.max_active != MAX_ACTIVE or str(context.device) != 'cuda'
            or p.device.type != 'cuda' or p.dtype != torch.float16 or model.training
            or getattr(model, '_phase_f_fusion', None) is not None):
        raise ValueError('F.12 requires the original FP16 eval target on CUDA, max_active=8')
    return (id(model), str(p.device), p.dtype, p.data_ptr(), context.max_active)


def _empty(cache):
    return not cache.in_forward and not cache.owned_slots and not any(cache.seq_lens)


class _EagerVerifyView:
    """Non-owning F.12 view: only guarded exact-verification graph dispatch is off."""
    def __init__(self, bank):
        self.bank = bank
        self.graphs = bank.graphs
        self.plan = bank.plan

    def view(self, variant):
        short, decode = self.bank.view(variant)
        return short, SimpleNamespace(q1=decode.q1, groups=decode.groups, verify={})


class ReplayLease:
    def __init__(self, owner, generation, variant):
        self._owner = owner
        self._generation = generation
        self.release_variant = variant

    def _engine(self):
        owner = self._owner
        if owner.generation != self._generation or owner.current is None or owner.poisoned:
            raise RuntimeError('Stale or invalid F.12 replay lease')
        return owner.current

    def __getattr__(self, name):
        return getattr(self._engine(), name)

    def step(self, arrivals, emit):
        engine = self._engine()
        try:
            return engine.step(arrivals, emit)
        except BaseException:
            self._owner.poisoned = True
            raise

    def get_stats(self):
        return {**self._engine().get_stats(), 'release_variant': self.release_variant,
                'release_inventory': self._owner.bank.inventory()}


class RuntimeOwner:
    def __init__(self, context, signature, *, components=None):
        self.model, self.signature = context.target, signature
        self.get_runtime, self.clear_runtime, Bank, self.make = components or _components()
        self.current = None
        self.generation = 0
        self.poisoned = False
        self.bank = None
        self.cache = None
        self.capture_wall_ms = 0.
        try:
            started = perf_counter()
            self.cache, self.decoder = self._shared(context)
            self.bank = Bank(self.model, self.cache, PLAN, compact=True)
            inventory = self.bank.inventory()
            if (inventory['prefill'], inventory['verify'], inventory['folded'], inventory['graph_count'],
                    inventory['legacy_q1'], inventory['legacy_groups']) != (24, 30, 3, 57, 0, 0):
                raise RuntimeError('Unexpected frozen F.12 graph inventory')
            self.capture_wall_ms = (perf_counter()-started)*1000
        except BaseException:
            self.poisoned = True
            if self.bank is not None:
                self.bank.close()
            self.clear_runtime(self.model)
            raise

    def _shared(self, context):
        return self.get_runtime(self.model, max_active=MAX_ACTIVE, max_seq_len=MAX_SEQ_LEN,
            dtype=next(self.model.parameters()).dtype, device=context.device,
            contiguous_fast_path=True)

    def _idle(self):
        if self.poisoned:
            raise RuntimeError('F.12 runtime poisoned; restart worker after failed capture/replay')
        if (self.current is not None and (self.current.has_work or self.current.active or self.current.waiting)) or not _empty(self.cache):
            raise RuntimeError('Cannot reset shared graph bank during an unfinished replay')

    def fresh(self, context, variant):
        self._idle()
        self.generation += 1
        self.current = None  # release previous prompt/prefix/proposer state before constructing engine
        try:
            cache, decoder = self._shared(context)
            if cache is not self.cache or decoder is not self.decoder:
                raise RuntimeError('Frozen graph storage was replaced outside F.12 owner')
            view = self.bank if variant == OPTIMIZED else _EagerVerifyView(self.bank)
            # Keep inner qualified variant and all scheduling/guard settings unchanged.
            self.current = self.make(context, OPTIMIZED, runtime=view, costs=COSTS)
            if self.current.cache is not self.cache or not _empty(self.cache):
                raise RuntimeError('Fresh F.12 engine failed cache ownership check')
            if (self.current.active or self.current.waiting or self.current.has_work
                    or self.current.prefix_cache.num_blocks or self.current.prefix_cache.children
                    or self.current.proposer.local or self.current.proposer.corpus):
                raise RuntimeError('Fresh F.12 replay leaked prior state')
            return ReplayLease(self, self.generation, variant)
        except BaseException:
            self.poisoned = True
            raise

    def close(self):
        self._idle()
        self.generation += 1
        self.current = None
        self.bank.close()  # destroy advanced captures before frozen graph/cache storage
        self.clear_runtime(self.model)
        self.bank = None
        self.cache = self.decoder = self.model = None


_OWNER = None


def make_frozen_engine(context, variant):
    global _OWNER
    if variant not in (OPTIMIZED, ABLATION):
        raise ValueError(f'Unknown frozen F.12 variant: {variant}')
    signature = _signature(context)
    if _OWNER is not None and (_OWNER.model is not context.target or _OWNER.signature != signature):
        clear_frozen_runtime()
    if _OWNER is None:
        _OWNER = RuntimeOwner(context, signature)
    return _OWNER.fresh(context, variant)


def runtime_info():
    if _OWNER is None:
        return None
    return dict(capture_wall_ms=_OWNER.capture_wall_ms, inventory=_OWNER.bank.inventory(),
                generation=_OWNER.generation)


def clear_frozen_runtime():
    """Benchmark lifecycle only; call after the previous replay has completed."""
    global _OWNER
    if _OWNER is not None:
        _OWNER.close()
        _OWNER = None
