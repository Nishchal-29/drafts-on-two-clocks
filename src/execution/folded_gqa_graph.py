"""Fold a Q1 GQA head group into the query sequence dimension, not KV heads.

Capture only ordinary decode. Q>1 verification and Stage A retain F.10.
Exactness is empirical: SDPA may choose a different reduction kernel.
"""
from unittest.mock import patch
import torch
from src.execution.bucketed_decode_graph import BucketDecoder
from src.execution.grouped_decode_graph import ExtendedBucketDecoder,GroupedAttentionRegistry,ExtendedRouter
from src.execution.f11_policy import route_label
from src.execution.f10_policy import route

def folded_attention(module,query,key,value,attention_mask=None,*args,**kwargs):
    b,h,q,d=query.shape
    if (q!=1 or key.ndim!=4 or key.shape!=value.shape or key.shape[0]!=b or key.shape[-1]!=d or
        h%key.shape[1] or attention_mask is None or tuple(attention_mask.shape)!=(b,1,1,key.shape[2]) or
        attention_mask.dtype!=torch.bool or kwargs.get('dropout',0.)!=0. or kwargs.get('is_causal',False)):
        raise RuntimeError('Unsupported folded Q1 SDPA semantics')
    kv=key.shape[1]
    # HF repeat_kv orders heads consecutively within each KV head.
    folded=query.reshape(b,kv,h//kv,d)
    z=torch.nn.functional.scaled_dot_product_attention(folded,key,value,attn_mask=attention_mask,
        dropout_p=0.,is_causal=False,scale=kwargs.get('scaling'))
    return z.reshape(b,1,h,d).contiguous(),None

class FoldedDecoder(ExtendedBucketDecoder):
    @torch.inference_mode()
    def _run_step(self):
        from transformers.models.qwen2 import modeling_qwen2
        if self.model.config._attn_implementation!='sdpa':raise RuntimeError('Pinned SDPA required')
        calls=0
        def wrap(original):
            def native(module,query,key,value,attention_mask=None,*args,**kwargs):
                nonlocal calls
                calls+=1
                if not self.group:return folded_attention(module,query,key,value,attention_mask,*args,**kwargs)
                out=torch.zeros((8,1,query.shape[1],query.shape[-1]),dtype=query.dtype,device=query.device)
                for indices,extent in zip(self.indices,(256,800),strict=True):
                    z,_=folded_attention(module,query.index_select(0,indices),key[:,:,:extent,:].index_select(0,indices),
                        value[:,:,:extent,:].index_select(0,indices),attention_mask[...,:extent].index_select(0,indices),*args,**kwargs)
                    out.index_copy_(0,indices,z)
                return out,None
            return native
        registry=GroupedAttentionRegistry(modeling_qwen2.ALL_ATTENTION_FUNCTIONS,wrap)
        with patch.object(modeling_qwen2,'ALL_ATTENTION_FUNCTIONS',registry):
            BucketDecoder._run_step(self)
        if calls!=self.model.config.num_hidden_layers:raise RuntimeError('Folded SDPA was not exercised at every layer')

def capture_folded(model,cache,bank,keys):
    if cache.owned_slots or cache.in_forward or any(cache.seq_lens):raise RuntimeError('Capture requires empty cache')
    graphs={}
    try:
        for k in sorted(set(keys)):
            bits=k.split(':');group=tuple(map(int,bits[1:])) if bits[0]=='group' else None
            if group is None and (bits[0]!='uniform' or int(bits[1]) not in (256,544,800)):raise ValueError(k)
            graphs[k]=FoldedDecoder(model,cache,800 if group else int(bits[1]),bank,group=group)
            bank.capture_rows[-1]['key']='folded:'+k
        cache.reset(zero_buffers=True);torch.cuda.synchronize()
        return graphs
    except BaseException:
        for g in graphs.values():g.close()
        raise

class FoldedRouter(ExtendedRouter):
    def __init__(self,reference,q1,groups,graphs,selection):
        super().__init__(reference,q1,groups)
        self.graphs,self.selection=graphs,selection
        self.last_route=None;self.last_choice=None
    def decode_batch(self,requests,*,return_margins=False):
        self.last_route=self.last_choice=None
        if requests and not return_margins:
            lengths=[self.reference.cache.get_seq_length(r.kv_slot_id) for r in requests]
            kind,key=route(lengths,self.q1,self.groups)
            self.last_route=route_label(lengths,(kind,key))
            self.last_choice=self.selection.get(self.last_route)
            if self.last_choice:return self.graphs[self.last_choice].decode_batch(requests)
            graph=self.groups[key] if kind=='group' else self.q1[key] if kind=='q1' else self.reference
            return graph.decode_batch(requests)
        return self.reference.decode_batch(requests,return_margins=return_margins)
