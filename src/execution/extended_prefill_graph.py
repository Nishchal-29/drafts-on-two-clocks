"""F.11 large-prefill shape-bank extension; keep the fingerprinted F.6 source unchanged.

Reuse F.6 capture, staging, replay and cleanup methods. The independent
constructor admits the seven trace-derived large shapes in addition to F.7.
"""
from time import perf_counter

import torch

from src.execution.prefill_graph import PrefillGraphBank, PrefillGraphCache


class ExtendedPrefillGraphBank(PrefillGraphBank):
    def __init__(self, model, cache, keys, *, warmups=2):
        from src.execution.f11_policy import eligible_shape
        keys = tuple(keys)
        if not keys or len(keys) != len(set(keys)) or not all(eligible_shape(k, cache.max_seq_len) for k in keys):
            raise ValueError('Invalid prefill capture plan')
        if cache.in_forward or cache.owned_slots or any(cache.seq_lens):
            raise RuntimeError('Capture requires empty live KV ownership')
        if model.training or warmups < 1:
            raise ValueError('Capture requires eval model and warmup')
        self.model, self.cache = model, cache
        self.device = cache.device
        self.graphs = {}
        self.inputs = {}
        self.masks = {}
        self.adapters = {}
        self.capture_rows = []
        self.closed = False
        self.replaying = False
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        before = self._memory()
        torch.cuda.reset_peak_memory_stats(self.device)
        started = perf_counter()
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream(device=self.device)
        self.replay_stream = torch.cuda.current_stream(self.device)
        self.slot = torch.zeros(1, dtype=torch.long, device=self.device)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        shape = (1, cache.num_kv_heads, cache.max_seq_len, cache.head_dim)
        self.staging_k = torch.empty(shape, dtype=cache.dtype, device=self.device)
        self.staging_v = torch.empty_like(self.staging_k)
        # Same allocations and static shapes regardless of request or slot.
        for old, chunk, final in keys:
            if chunk not in self.inputs:
                self.inputs[chunk] = torch.full((1, chunk), 17, dtype=torch.long, device=self.device)
            self.masks[old, chunk, final] = (None if old == 0 else
                cache.positions[:old+chunk][None, None, None, :] <=
                cache.positions[old:old+chunk][None, None, :, None])
            self.adapters[old, chunk, final] = PrefillGraphCache(self, old, chunk)
        try:
            for key in keys:
                try:
                    self._capture(key, warmups)
                except Exception as exc:
                    raise RuntimeError(f'Prefill graph capture failed for {key}') from exc
            # Capture writes only unowned slot 0. Restore the same pristine
            # live KV/logical state as the existing decoder runtime reset.
            cache.reset(zero_buffers=True)
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            after = self._memory()
            self.memory = dict(before=before, after=after,
                resident_allocated_mib=max(0., after['allocated_mib']-before['allocated_mib']),
                resident_reserved_mib=max(0., after['reserved_mib']-before['reserved_mib']),
                device_free_delta_mib=before['device_free_mib']-after['device_free_mib'],
                capture_peak_allocated_delta_mib=max(0., after['peak_allocated_mib']-before['allocated_mib']),
                staging_mib=2*self.staging_k.numel()*self.staging_k.element_size()/2**20,
                capture_wall_ms=(perf_counter()-started)*1000,
                graph_count=len(self.graphs))
        except BaseException:
            # Do not continue benchmarking an invalidated capture stream.
            self.closed = True
            raise



class PrefillView:
    """Non-owning dispatch view: exploratory captures never imply admission."""
    def __init__(self,bank,keys):
        self.bank=bank;self.keys=frozenset(map(tuple,keys))
        if not self.keys<=bank.graphs.keys():raise ValueError('Unknown prefill graph')
    def __getattr__(self,k):return getattr(self.bank,k)
    def supports(self,key):return key in self.keys and self.bank.supports(key)
    def replay(self,ids,slot,key):
        if not self.supports(key):raise RuntimeError('Unqualified prefill graph')
        return self.bank.replay(ids,slot,key)
