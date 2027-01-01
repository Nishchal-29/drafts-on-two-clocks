"""Standalone ragged prefill-only forward for pristine pinned Qwen2.

No decode rows, padding, model patching, prefix lookup/publication or recovery.
The caller owns request offsets and commits; only successful KV append lengths
are published here. Failed writes may dirty an invalid suffix, never valid KV.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from src.execution.f42_policy import layout

PROJECTIONS = "projections_mlp"
ATTENTION = "segment_sdpa_kv"
LOGITS = "lm_head_gather"


@dataclass
class PackedPrefillResult:
    tokens: list[int | None]
    device_ids: torch.Tensor
    final_segment_indices: tuple[int, ...]
    physical_rows: int
    attention_calls: int


class PackedPrefillExecutor:
    def __init__(self, model, cache):
        if model.training or model.config._attn_implementation != "sdpa":
            raise ValueError("Expected eval-mode Qwen2 SDPA")
        if any(t!="full_attention" for t in model.config.layer_types):
            raise ValueError("Only full attention supported")
        if getattr(model,"_phase_f_fusion",None) is not None:
            raise ValueError("Use pristine unfused weights")
        self.model,self.cache=model,cache
        self.heads=model.config.num_attention_heads
        self.head_dim=cache.head_dim

    def _attention(self, attn, q, k, v, mask, causal):
        out,_=sdpa_attention_forward(attn,q,k,v,mask,dropout=0.,
                                     scaling=attn.scaling,is_causal=causal)
        if out.shape!=(1,q.shape[2],self.heads,self.head_dim):
            raise RuntimeError("Unexpected isolated SDPA output shape")
        return out.reshape(1,q.shape[2],-1)

    @torch.inference_mode()
    def forward(self, requests, chunks, *, profile=None):
        """Append exactly the stated chunks; return final endpoints only.

        Optional profile(bucket) is a context factory for untimed diagnostic
        CUDA events; no events or margin calculations in the normal path.
        """
        cache,model=self.cache,self.model
        if cache.in_forward or len(requests)!=len(chunks):
            raise ValueError("Expected idle cache and one chunk per request")
        if len({r.request_id for r in requests})!=len(requests):
            raise ValueError("Duplicate request")
        entries=[]
        for r,c in zip(requests,chunks,strict=True):
            if (r.prefill_done or r.is_finished or r.emitted_count or r.output_ids or
                r.last_token is not None or r.speculative_kv or r.kv_slot_id not in cache.owned_slots):
                raise ValueError("Only owned, unfinished prefill requests are permitted")
            if cache.get_seq_length(r.kv_slot_id)!=r.prefill_offset:
                raise ValueError("Request cursor/KV mismatch")
            entries.append((r.kv_slot_id,r.prefill_offset,c,len(r.prompt_ids)))
        segments,physical,indices=layout(entries,cache.max_active,cache.max_seq_len)
        scope=profile if profile is not None else lambda _:nullcontext()
        # Setup is once per group, masks/positions reused across all layers.
        with scope(PROJECTIONS):
            pos=[]
            ids=[]
            masks=[]
            for r,s in zip(requests,segments,strict=True):
                end=s.old_length+s.chunk
                p=cache.positions[s.old_length:end]
                pos.append(p)
                ids.append(torch.tensor([r.prompt_ids[s.old_length:end]],dtype=torch.long,
                                        device=cache.device) if r.prompt_tensor is None else
                           r.prompt_tensor[:,s.old_length:end])
                masks.append(None if s.old_length==0 or s.chunk==1 else
                             cache.positions[None,None,None,:end]<=p[None,None,:,None])
            position_ids=torch.cat(pos).unsqueeze(0)
            hidden=model.model.embed_tokens(torch.cat(ids,dim=1))
            cos,sin=model.model.rotary_emb(hidden,position_ids)
            shape=(1,physical,-1,self.head_dim)
        cache.in_forward=True
        calls=0
        try:
            for li,layer in enumerate(model.model.layers):
                with scope(PROJECTIONS):
                    residual=hidden
                    hidden=layer.input_layernorm(hidden)
                    attn=layer.self_attn
                    q=attn.q_proj(hidden).view(shape).transpose(1,2)
                    k=attn.k_proj(hidden).view(shape).transpose(1,2)
                    v=attn.v_proj(hidden).view(shape).transpose(1,2)
                    q,k=apply_rotary_pos_emb(q,k,cos,sin)
                with scope(ATTENTION):
                    outputs=[]
                    lk,lv=cache.k_cache[li],cache.v_cache[li]
                    for s,mask in zip(segments,masks,strict=True):
                        slot,old=s.slot,s.old_length
                        new=old+s.chunk
                        packed=slice(s.start,s.end)
                        # No full-KV clone/gather or padded attention across rows.
                        lk[slot,:,old:new,:].copy_(k[0,:,packed,:])
                        lv[slot,:,old:new,:].copy_(v[0,:,packed,:])
                        outputs.append(self._attention(attn,q[:,:,packed,:],
                            lk[slot:slot+1,:,:new,:],lv[slot:slot+1,:,:new,:],
                            mask,old==0 and s.chunk>1))
                        calls+=1
                with scope(PROJECTIONS):
                    hidden=residual+attn.o_proj(torch.cat(outputs,dim=1))
                    residual=hidden
                    hidden=residual+layer.mlp(layer.post_attention_layernorm(hidden))
            with scope(PROJECTIONS):
                hidden=model.model.norm(hidden)
            with scope(LOGITS):
                final_segments=tuple(i for i,s in enumerate(segments) if s.final)
                tokens=[None]*len(segments)
                if indices:
                    index=torch.tensor(indices,dtype=torch.long,device=cache.device)
                    logits=model.lm_head(hidden.index_select(1,index))[0]
                    device_ids=logits.argmax(dim=-1)
                    for i,t in zip(final_segments,device_ids.tolist(),strict=True):
                        tokens[i]=t
                else:
                    device_ids=torch.empty(0,dtype=torch.long,device=cache.device)
            result=PackedPrefillResult(tokens,device_ids,final_segments,physical,calls)
            # Host result is complete; no logical prefix/offset was touched.
            for s in segments:
                cache.seq_lens[s.slot]=s.old_length+s.chunk
            return result
        finally:
            cache.in_forward=False
