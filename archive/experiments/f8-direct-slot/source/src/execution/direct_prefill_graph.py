"""F.8 direct-slot CUDA Graphs: exact eager B=1 KV views, no KV staging.

The physical slot is a capture-time constant, never a request identity.
Graphs share a private workspace pool and run serially on one stream.
Capture is strictly offline and all visible slots are qualified individually.
"""
from time import perf_counter

import torch
from transformers.cache_utils import Cache

from src.execution.prefill_graph import PrefillGraphBank


class DirectPrefillCache(Cache):
    def __init__(self, cache, slot, old, chunk):
        super().__init__(layers=[])
        self.cache, self.slot = cache, slot
        self.old, self.end = old, old+chunk

    def get_seq_length(self, layer_idx=0):
        return self.old

    def get_max_cache_shape(self, layer_idx=0):
        return self.cache.max_seq_len

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # Exactly StaticKVCacheManager.update's B=1 copy and full-stride
        # views. The slot/offset are fixed Python integers at capture time.
        slot, old, end = self.slot, self.old, self.end
        k, v = self.cache.k_cache[layer_idx], self.cache.v_cache[layer_idx]
        k[slot, :, old:end, :].copy_(key_states[0])
        v[slot, :, old:end, :].copy_(value_states[0])
        return k[slot:slot+1, :, :end, :], v[slot:slot+1, :, :end, :]


def _valid_shape(key, max_length):
    return (len(key)==3 and type(key[0]) is int and type(key[1]) is int and
            type(key[2]) is bool and 0<=key[0] and 0<key[1] and
            key[0]+key[1]<=max_length)


class DirectPrefillGraphBank(PrefillGraphBank):
    """One exact-shape graph per physical KV slot, bounded to 24 captures."""
    def __init__(self, model, cache, keys, *, slots=None, max_graphs=24, warmups=2, shared_bank=None):
        keys=tuple(tuple(k) for k in keys)
        slots=tuple(range(cache.max_active)) if slots is None else tuple(slots)
        if (not keys or not slots or len(set(keys))!=len(keys) or len(set(slots))!=len(slots)
                or not all(_valid_shape(k,cache.max_seq_len) for k in keys)
                or not all(type(s) is int and 0<=s<cache.max_active for s in slots)
                or len(keys)*len(slots)>min(24,max_graphs)):
            raise ValueError('Invalid bounded direct-slot capture plan')
        if cache.in_forward or cache.owned_slots or any(cache.seq_lens):
            raise RuntimeError('Direct graph capture requires unowned, empty KV cache')
        if model.training or warmups<1:
            raise ValueError('Direct graph capture requires eval model and warmup')
        if shared_bank is not None and (shared_bank.closed or shared_bank.model is not model
                or shared_bank.cache is not cache or
                torch.cuda.current_stream(cache.device)!=shared_bank.replay_stream):
            raise ValueError('Cannot share incompatible prefill graph pool')
        self.model,self.cache,self.device=model,cache,cache.device
        self.keys,self.slots=keys,slots
        self.graphs={}; self.inputs={}; self.masks={}; self.adapters={}; self.capture_rows=[]
        self.closed=False; self.replaying=False
        torch.cuda.synchronize(self.device); torch.cuda.empty_cache()
        before=self._memory(); torch.cuda.reset_peak_memory_stats(self.device)
        started=perf_counter()
        self.pool=shared_bank.pool if shared_bank is not None else torch.cuda.graph_pool_handle()
        self.stream=shared_bank.stream if shared_bank is not None else torch.cuda.Stream(device=self.device)
        self.replay_stream=torch.cuda.current_stream(self.device)
        self.token=torch.zeros((1,1),dtype=torch.long,device=self.device)
        self.storage_identity=(cache.k_cache.data_ptr(),cache.v_cache.data_ptr())
        for old,q,final in keys:
            shape=(old,q,final)
            if q not in self.inputs:
                self.inputs[q]=torch.full((1,q),17,dtype=torch.long,device=self.device)
            self.masks[shape]=(None if old==0 else
                cache.positions[:old+q][None,None,None,:] <=
                cache.positions[old:old+q][None,None,:,None])
            for slot in slots:
                key=(slot,*shape)
                self.adapters[key]=DirectPrefillCache(cache,slot,old,q)
        try:
            for shape in keys:
                for slot in slots:
                    self._capture((slot,*shape),warmups)
            cache.reset(zero_buffers=True)
            torch.cuda.synchronize(self.device); torch.cuda.empty_cache()
            after=self._memory()
            self.memory=dict(before=before,after=after,
                resident_allocated_mib=max(0.,after['allocated_mib']-before['allocated_mib']),
                resident_reserved_mib=max(0.,after['reserved_mib']-before['reserved_mib']),
                capture_peak_allocated_delta_mib=max(0.,after['peak_allocated_mib']-before['allocated_mib']),
                device_free_delta_mib=before['device_free_mib']-after['device_free_mib'],
                staging_mib=0.,capture_wall_ms=(perf_counter()-started)*1000,
                graph_count=len(self.graphs),shape_count=len(keys),slots=list(slots),
                shared_pool=shared_bank is not None)
        except BaseException:
            # A failed CUDA capture can invalidate the context; do not fall
            # back and benchmark possibly corrupted CUDA state.
            self.closed=True
            raise

    @torch.inference_mode()
    def _run(self, key):
        _,old,q,final=key
        shape=(old,q,final)
        kw=dict(input_ids=self.inputs[q],
                position_ids=self.cache.positions[old:old+q].unsqueeze(0),
                attention_mask={'full_attention':self.masks[shape]},
                past_key_values=self.adapters[key],use_cache=True,return_dict=True)
        if final:
            out=self.model(**kw,logits_to_keep=1)
            if out.logits.shape[:2]!=(1,1):
                raise RuntimeError('Selective LM head output shape changed')
            self.token.copy_(out.logits[:,-1,:].argmax(dim=-1,keepdim=True))
        else:
            self.model.model(**kw)

    def supports(self, shape, slot=None):
        # The F.6 executor only knows shape before dispatch. A shape is
        # universally supported only when every physical slot is captured.
        if self.closed: return False
        shape=tuple(shape)
        if slot is not None: return (slot,*shape) in self.graphs
        return all((s,*shape) in self.graphs for s in range(self.cache.max_active))

    @torch.inference_mode()
    def replay(self, ids, slot, shape):
        old,q,final=shape
        if (not self.supports(shape,slot) or self.replaying or self.cache.in_forward
                or slot not in self.cache.owned_slots or self.cache.seq_lens[slot]!=old
                or ids.shape!=(1,q) or ids.dtype!=torch.long or ids.device!=self.cache.k_cache.device
                or torch.cuda.current_stream(self.device)!=self.replay_stream
                or self.storage_identity!=(self.cache.k_cache.data_ptr(),self.cache.v_cache.data_ptr())):
            raise RuntimeError('Invalid direct-slot graph replay state')
        self.replaying=True
        try:
            self.inputs[q].copy_(ids)
            self.graphs[(slot,*shape)].replay()
            next_token=self.token.clone() if final else None
            self.cache.seq_lens[slot]=old+q
            return next_token
        finally:
            self.replaying=False

    def close(self):
        if self.closed and not self.graphs: return
        torch.cuda.synchronize(self.device)
        self.closed=True
        for g in self.graphs.values(): g.reset()
        self.graphs.clear(); self.adapters.clear(); self.inputs.clear(); self.masks.clear()
        self.token=None


class CombinedPrefillBank:
    """Short graphs remain identical; only qualified large shapes route direct."""
    def __init__(self, short, direct=None):
        self.short,self.direct=short,direct
        self.cache,self.model=short.cache,short.model
        if direct is not None and (direct.cache is not self.cache or direct.model is not self.model):
            raise ValueError('Graph bank storage mismatch')

    def route(self, key, slot=None):
        if self.direct is not None and self.direct.supports(key,slot):
            return 'direct'
        if self.short.supports(key): return 'short'
        return 'eager'

    def supports(self, key):
        return self.route(key)!='eager'

    def replay(self, ids, slot, key):
        route=self.route(key,slot)
        if route=='direct': return self.direct.replay(ids,slot,key)
        if route=='short': return self.short.replay(ids,slot,key)
        raise RuntimeError('Unsupported combined graph shape')
