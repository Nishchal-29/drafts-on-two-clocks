"""Exact-shape prefill CUDA graphs, independent of the scheduler.

One shared attention staging *layer*, not a second request cache. The real
static KV cache remains authoritative. All graphs are independent and replay
serially on one stream; inputs, output token and staging live outside the
shared graph pool. No graph-private output escapes a call.
"""
from time import perf_counter

import torch
from transformers.cache_utils import Cache


class PrefillGraphCache(Cache):
    """Fixed exact extent, dynamic slot. Preserve eager B=1 KV strides."""
    def __init__(self, bank, old, chunk):
        super().__init__(layers=[])
        self.bank = bank
        self.old, self.end = old, old + chunk

    def get_seq_length(self, layer_idx=0):
        return self.old

    def get_max_cache_shape(self, layer_idx=0):
        return self.bank.cache.max_seq_len

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        b = self.bank
        old, end = self.old, self.end
        # Gather a single slot into contiguous, full-stride B=1 staging. The
        # *attention* sees only [:end], exactly as StaticKVCacheManager.update.
        # No gather is necessary for a cold prefill. Staging is reused layer
        # by layer after attention on the same stream has consumed it.
        for live, staging, states in ((b.cache.k_cache[layer_idx], b.staging_k, key_states),
                                      (b.cache.v_cache[layer_idx], b.staging_v, value_states)):
            if old:
                torch.index_select(live, 0, b.slot, out=staging)
            target = staging[:, :, old:end, :]
            target.copy_(states)
            # Write only new positions of the selected live slot. Do not
            # publish a scratch cache or touch another request's retained KV.
            live[:, :, old:end, :].index_copy_(0, b.slot, target)
        return b.staging_k[:, :, :end, :], b.staging_v[:, :, :end, :]


class PrefillGraphBank:
    """Pre-capture bounded shapes while the shared live cache is empty.

    Out-of-bank shapes are handled by the caller's ordinary eager executor.
    Capture errors are fatal to this experiment (a failed CUDA capture can
    poison the context). No lazy capture or recapture in timed replays.
    """
    def __init__(self, model, cache, keys, *, warmups=2):
        from phase_f6_policy import eligible_shape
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

    def _memory(self):
        free,total=torch.cuda.mem_get_info(self.device)
        return dict(allocated_mib=torch.cuda.memory_allocated(self.device)/2**20,
                    reserved_mib=torch.cuda.memory_reserved(self.device)/2**20,
                    peak_allocated_mib=torch.cuda.max_memory_allocated(self.device)/2**20,
                    device_free_mib=free/2**20,device_total_mib=total/2**20)

    @torch.inference_mode()
    def _run(self, key):
        old, chunk, final = key
        kw = dict(input_ids=self.inputs[chunk],
                  position_ids=self.cache.positions[old:old+chunk].unsqueeze(0),
                  attention_mask={'full_attention': self.masks[key]},
                  past_key_values=self.adapters[key], use_cache=True, return_dict=True)
        if final:
            out = self.model(**kw, logits_to_keep=1)
            if out.logits.shape[:2] != (1, 1):
                raise RuntimeError('Selective LM head output shape changed')
            self.token.copy_(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))
        else:
            self.model.model(**kw)

    def _capture(self, key, warmups):
        started = perf_counter()
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            for _ in range(warmups):
                self._run(key)
        current.wait_stream(self.stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
            self._run(key)
        torch.cuda.synchronize(self.device)
        self.graphs[key] = graph
        self.capture_rows.append(dict(key=list(key), capture_wall_ms=(perf_counter()-started)*1000))
        print('PREFILL GRAPH CAPTURE', key, self.capture_rows[-1]['capture_wall_ms'], 'ms', flush=True)

    def supports(self, key):
        return not self.closed and key in self.graphs

    @torch.inference_mode()
    def replay(self, ids, slot, key):
        old, chunk, final = key
        if (not self.supports(key) or self.replaying or self.cache.in_forward or
            slot not in self.cache.owned_slots or self.cache.seq_lens[slot] != old or
            ids.shape != (1, chunk) or ids.dtype != torch.long or ids.device != self.cache.k_cache.device or
            torch.cuda.current_stream(self.device) != self.replay_stream):
            raise RuntimeError('Invalid prefill graph replay state')
        self.replaying = True
        try:
            # Ordered on the caller's current stream: graph -> optional token
            # clone -> prefix publication/next forward. The scheduler is single
            # threaded; never concurrently replay graphs sharing this pool.
            self.inputs[chunk].copy_(ids)
            self.slot.fill_(slot)
            self.graphs[key].replay()
            next_token = self.token.clone() if final else None
            self.cache.seq_lens[slot] = old+chunk
            return next_token
        finally:
            self.replaying = False

    def close(self):
        torch.cuda.synchronize(self.device)
        self.closed = True
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.adapters.clear()
        self.inputs.clear()
        self.masks.clear()
        self.staging_k = self.staging_v = self.slot = self.token = None
