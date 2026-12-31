"""F.10 CUDA decode graphs. Full physical B=8 projections/MLP and KV writes.

Only SDPA is partitioned by dynamic slot indices; no request-ID specialization.
The SDPA hook is scoped to warmup/capture, never installed during replay.
"""
from time import perf_counter
from unittest.mock import patch
import torch
from src.execution.bucketed_decode_graph import BucketDecoder,BucketSlotCache
from src.execution.exact_verify_graph import SharedDecodeBank,ExactVerifyGraph
from src.execution.f10_policy import EXTENTS,group_key,route,MAX_GROUPS,MAX_EXTRA_VERIFY
from src.execution.f9_policy import MAX_VERIFY_GRAPHS


def grouped_attention_forward(original,module,query,key,value,mask,groups,*args,**kwargs):
    """Call the native HF SDPA interface per group, before its GQA expansion."""
    if (query.ndim!=4 or query.shape[0]!=8 or query.shape[2]!=1 or
        key.shape[0]!=8 or key.shape!=value.shape or key.shape[2]!=800 or
        mask is None or tuple(mask.shape)!=(8,1,1,800) or mask.dtype!=torch.bool or
        kwargs.get('dropout',0.)!=0.):
        raise RuntimeError('Unexpected grouped Q1 SDPA semantics')
    out=None
    for indices,extent in zip(groups,(256,800),strict=True):
        # Slice native KV heads BEFORE gathering and before repeat_kv.
        q=query.index_select(0,indices)
        k=key[:,:,:extent,:].index_select(0,indices)
        v=value[:,:,:extent,:].index_select(0,indices)
        m=mask[...,:extent].index_select(0,indices)
        z,weights=original(module,q,k,v,m,*args,**kwargs)
        if weights is not None or z.shape!=(indices.numel(),1,query.shape[1],query.shape[-1]):
            raise RuntimeError('Unexpected native SDPA result layout')
        if out is None:out=torch.zeros((8,*z.shape[1:]),dtype=z.dtype,device=z.device)
        out.index_copy_(0,indices,z)
    # Dummy rows keep zero attention; their only KV writes are at sentinel 839.
    return out,None


class GroupedAttentionRegistry:
    """Local Qwen2 registry proxy scoped to capture, not a process-wide registration."""
    def __init__(self,registry,wrap):
        self.registry,self.wrap=registry,wrap
    def get_interface(self,key,*args,**kwargs):
        fn=self.registry.get_interface(key,*args,**kwargs)
        return self.wrap(fn) if key=='sdpa' else fn
    def __getitem__(self,key):
        fn=self.registry[key]
        return self.wrap(fn) if key=='sdpa' else fn
    def get(self,key,*args,**kwargs):
        fn=self.registry.get(key,*args,**kwargs)
        return self.wrap(fn) if key=='sdpa' else fn
    def __getattr__(self,key):return getattr(self.registry,key)


class ExtendedBucketDecoder(BucketDecoder):
    def __init__(self,model,cache,extent,shared,*,group=None):
        if extent not in EXTENTS[:-1] or cache.max_seq_len!=840 or cache.max_active!=8:
            raise ValueError('Invalid extended Q1 extent/physical cache')
        self.model,self.cache,self.device=model,cache,cache.device
        self.B,self.S=8,extent; self.dummy_pos=839
        self.group=tuple(group) if group is not None else None
        self.key=('group',*self.group) if self.group else extent
        if self.group:
            a,b=self.group
            if extent!=800 or min(a,b)<1 or a+b>8: raise ValueError('Invalid group layout')
            self.indices=(torch.arange(a,device=self.device),torch.arange(a,a+b,device=self.device))
        self.static_input_ids=torch.zeros((8,1),dtype=torch.long,device=self.device)
        self.dummy_token=torch.zeros((1,1),dtype=torch.long,device=self.device)
        self.static_pos_ids=torch.full((8,1),839,dtype=torch.long,device=self.device)
        self.static_scatter_idx=torch.full((8,cache.num_kv_heads,1,cache.head_dim),839,dtype=torch.long,device=self.device)
        self.static_mask=torch.ones((8,1,1,extent),dtype=torch.bool,device=self.device)
        self.static_next_tokens=torch.zeros((8,1),dtype=torch.long,device=self.device)
        self.static_logits=None;self.graph=None;self.replay_stream=shared.replay_stream
        self.adapter=BucketSlotCache(cache,self.static_scatter_idx,extent)
        shared.capture(self,self._run_step)

    @torch.inference_mode()
    def _run_step(self):
        if not self.group: return super()._run_step()
        from transformers.models.qwen2 import modeling_qwen2
        if self.model.config._attn_implementation!='sdpa':
            raise RuntimeError('F.10 grouped capture requires pinned Qwen2 SDPA')
        calls=0
        def wrap(original):
            def grouped(module,query,key,value,attention_mask=None,*args,**kwargs):
                nonlocal calls
                calls+=1
                return grouped_attention_forward(original,module,query,key,value,attention_mask,
                    self.indices,*args,**kwargs)
            return grouped
        registry=GroupedAttentionRegistry(modeling_qwen2.ALL_ATTENTION_FUNCTIONS,wrap)
        with patch.object(modeling_qwen2,'ALL_ATTENTION_FUNCTIONS',registry):
            super()._run_step()
        if calls!=self.model.config.num_hidden_layers:
            raise RuntimeError(f'Grouped SDPA exposure {calls} != {self.model.config.num_hidden_layers}')

    @torch.inference_mode()
    def decode_batch(self,requests,*,return_margins=False):
        if return_margins: raise ValueError('Stage A must use original Q1 graph')
        if not requests: return []
        if self.graph is None or self.cache.in_forward or torch.cuda.current_stream(self.device)!=self.replay_stream:
            raise RuntimeError('Invalid extended Q1 replay state')
        slots=[r.kv_slot_id for r in requests]
        if len(set(slots))!=len(slots) or not set(slots)<=self.cache.owned_slots:
            raise ValueError('Unexpected slot ownership')
        lengths=[self.cache.get_seq_length(s) for s in slots]
        if self.group:
            if group_key(lengths)!=self.group: raise RuntimeError('Unexpected grouped Q1 layout')
            short=[s for s,n in zip(slots,lengths) if n<256]
            long=[s for s,n in zip(slots,lengths) if n>=576]
            for dst,src in zip(self.indices,(short,long),strict=True):
                dst.copy_(torch.tensor(src,dtype=torch.long))
        return super().decode_batch(requests,return_margins=False)


class ExtendedRouter:
    def __init__(self,reference,q1,groups):
        self.reference,self.q1,self.groups=reference,q1,groups
    def decode_batch(self,requests,*,return_margins=False):
        if not requests or return_margins:
            return self.reference.decode_batch(requests,return_margins=return_margins)
        lengths=[self.reference.cache.get_seq_length(r.kv_slot_id) for r in requests]
        kind,key=route(lengths,self.q1,self.groups)
        graph=self.groups[key] if kind=='group' else self.q1[key] if kind=='q1' else self.reference
        return graph.decode_batch(requests)


class ExtendedDecodeBank(SharedDecodeBank):
    """Reuse F.9 shared-pool capture protocol; separate lifetime for each bank."""
    def __init__(self,model,cache,short,q1_keys,verify_keys,group_keys=()):
        q1_keys=list(q1_keys);verify_keys=list(map(tuple,verify_keys));group_keys=list(map(tuple,group_keys))
        if (cache.in_forward or cache.owned_slots or any(cache.seq_lens) or model.training or
            short.cache is not cache or short.model is not model or short.closed or
            len(set(q1_keys))!=len(q1_keys) or any(k not in EXTENTS[:-1] for k in q1_keys) or
            len(set(verify_keys))!=len(verify_keys) or len(verify_keys)>MAX_VERIFY_GRAPHS+MAX_EXTRA_VERIFY or
            len(group_keys)>MAX_GROUPS or len(set(group_keys))!=len(group_keys)):
            raise ValueError('Invalid F.10 capture plan')
        self.cache,self.model,self.pool,self.stream=cache,model,short.pool,short.stream
        self.replay_stream=short.replay_stream
        self.q1={};self.verify={};self.groups={};self.capture_rows=[];self.closed=False
        torch.cuda.synchronize();torch.cuda.empty_cache()
        def mem():
            return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20)
        before=mem();torch.cuda.reset_peak_memory_stats();start=perf_counter()
        try:
            for k in q1_keys:
                # Keep the inherited F.9 graph implementation identical for its old buckets.
                cls=BucketDecoder if k in (128,256,512) else ExtendedBucketDecoder
                self.q1[k]=cls(model,cache,k,self)
            for k in verify_keys: self.verify[k]=ExactVerifyGraph(model,cache,k,self)
            for k in group_keys: self.groups[k]=ExtendedBucketDecoder(model,cache,800,self,group=k)
            cache.reset(zero_buffers=True);torch.cuda.synchronize();torch.cuda.empty_cache()
            self.memory=dict(before=before,after=mem(),capture_ms=(perf_counter()-start)*1000,
                capture_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                graph_count=len(self.q1)+len(self.verify)+len(self.groups),shared_pool=True)
        except BaseException:
            self.close();raise
    def close(self):
        if self.closed: return
        torch.cuda.synchronize()
        for g in self.groups.values():g.close()
        self.groups.clear()
        super().close()
