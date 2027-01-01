"""Standalone one-prefill packed Qwen2 forward. No scheduler/model patching.

Uses the pinned model's own projections, norms, RoPE, MLP and HF SDPA helper.
Only attention splits; optional pad rows have zero input embeddings and never
address cache storage or the LM head. The cache append is transactional.
"""
from dataclasses import dataclass
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from src.execution.hybrid_plan import packed_layout
from src.speculative.numerics import top_two_margin


@dataclass
class HybridResult:
    decode_ids: list[int]
    decode_margins: list[float]
    prefill_id: int | None
    prefill_margin: float | None
    real_rows: int
    physical_rows: int
    device_ids: torch.Tensor


class HybridExecutor:
    """Shares an existing static KV manager; owns no parameters or graph.

    The caller owns request metadata and commits. Forward appends exactly one
    token per decode slot and the selected prefill chunk. Request state is not
    changed by this function. On failure valid KV lengths remain unchanged.
    """
    def __init__(self, model, cache):
        if model.training or model.config._attn_implementation != 'sdpa':
            raise ValueError('Hybrid requires eval-mode Qwen2 with SDPA')
        if any(t != 'full_attention' for t in model.config.layer_types):
            raise ValueError('Hybrid supports full attention only')
        if getattr(model, '_phase_f_fusion', None) is not None:
            raise ValueError('Use pristine unfused weights for F.3')
        self.model = model
        self.cache = cache
        self.device = cache.device
        self.head_dim = cache.head_dim
        self.heads = model.config.num_attention_heads
        self.kv_heads = cache.num_kv_heads

    def _attention(self, attn, q, k, v, mask, causal):
        # Same HF SDPA helper as the existing Qwen2 forward, including GQA
        # handling and scale. It returns [B, Q, H, D].
        output, _ = sdpa_attention_forward(attn, q, k, v, mask, dropout=0.,
                                           scaling=attn.scaling, is_causal=causal)
        if output.shape != (q.shape[0],q.shape[2],self.heads,self.head_dim):
            raise RuntimeError(f'Unexpected SDPA output shape {output.shape}')
        return output

    @torch.inference_mode()
    def forward(self, decoding, prefill, chunk_size, *, pad_to_8=False):
        cache, model = self.cache,self.model
        if cache.in_forward or not decoding or prefill.prefill_done:
            raise ValueError('Need idle cache, decode and unfinished prefill')
        b = len(decoding)
        slots = [r.kv_slot_id for r in decoding]
        old = [cache.get_seq_length(s) for s in slots]
        ps = prefill.kv_slot_id
        po = cache.get_seq_length(ps)
        c = min(chunk_size,prefill.remaining_prefill)
        final = c == prefill.remaining_prefill
        if po != prefill.prefill_offset:
            raise ValueError('Prefill cursor/KV mismatch')
        if any(not r.prefill_done or r.is_finished or r.last_token is None or
               n != len(r.prompt_ids)+r.emitted_count-1 for r,n in zip(decoding,old,strict=True)):
            raise ValueError('Decode state/KV mismatch')
        segments, physical, logit_indices = packed_layout(slots,old,ps,po,c,final,cache.max_seq_len,pad_to_8)
        real = b+c
        # One small setup per forward; no per-request loops inside layers.
        dslots = torch.tensor(slots,dtype=torch.long,device=self.device)
        dpos = torch.tensor(old,dtype=torch.long,device=self.device)
        ppos = cache.positions[po:po+c]
        pad = physical-real
        position_ids = torch.cat((dpos,ppos,cache.positions[:pad]*0)).unsqueeze(0)
        decode_ids = torch.cat([r.last_token for r in decoding],dim=1)
        if prefill.prompt_tensor is None:
            pids=torch.tensor([prefill.prompt_ids[po:po+c]],dtype=torch.long,device=self.device)
        else:
            pids=prefill.prompt_tensor[:,po:po+c]
        ids=torch.cat((decode_ids,pids),dim=1)
        hidden=model.model.embed_tokens(ids)
        if pad:
            hidden=torch.cat((hidden,hidden.new_zeros((1,pad,hidden.shape[-1]))),dim=1)
        cos,sin=model.model.rotary_emb(hidden,position_ids)
        # Decode uses the graph's full physical K axis and request masks. Use
        # views when contiguous, one vectorized gather otherwise.
        dmask=cache.positions[None,None,None,:]<=dpos[:,None,None,None]
        pmask=None if po==0 else cache.positions[None,None,None,:po+c]<=ppos[None,None,:,None]
        contiguous=all(s==slots[0]+i for i,s in enumerate(slots))
        scatter_idx=dpos[:,None,None,None].expand(b,self.kv_heads,1,self.head_dim)
        head_shape=(1,physical,-1,self.head_dim)
        lindex=torch.tensor(logit_indices,dtype=torch.long,device=self.device)
        cache.in_forward=True
        try:
            for li,layer in enumerate(model.model.layers):
                residual=hidden
                hidden=layer.input_layernorm(hidden)
                attn=layer.self_attn
                q=attn.q_proj(hidden).view(head_shape).transpose(1,2)
                k=attn.k_proj(hidden).view(head_shape).transpose(1,2)
                v=attn.v_proj(hidden).view(head_shape).transpose(1,2)
                q,k=apply_rotary_pos_emb(q,k,cos,sin)
                # [1,H,B,D] -> [B,H,1,D]. No Python loop over decode slots.
                qd=q[0,:,:b,:].transpose(0,1).unsqueeze(2)
                kd=k[0,:,:b,:].transpose(0,1).unsqueeze(2)
                vd=v[0,:,:b,:].transpose(0,1).unsqueeze(2)
                lk,lv=cache.k_cache[li],cache.v_cache[li]
                if contiguous:
                    dkeys=lk[slots[0]:slots[0]+b]
                    dvalues=lv[slots[0]:slots[0]+b]
                    dkeys.scatter_(2,scatter_idx,kd)
                    dvalues.scatter_(2,scatter_idx,vd)
                else:
                    lk.permute(0,2,1,3)[dslots,dpos]=kd[:,:,0,:]
                    lv.permute(0,2,1,3)[dslots,dpos]=vd[:,:,0,:]
                    dkeys=lk.index_select(0,dslots)
                    dvalues=lv.index_select(0,dslots)
                dout=self._attention(attn,qd,dkeys,dvalues,dmask,False).reshape(1,b,-1)
                # One contiguous prefill slice, strictly isolated from decode.
                lk[ps,:,po:po+c,:].copy_(k[0,:,b:real,:])
                lv[ps,:,po:po+c,:].copy_(v[0,:,b:real,:])
                pout=self._attention(attn,q[:,:,b:real,:],lk[ps:ps+1,:,:po+c,:],
                                     lv[ps:ps+1,:,:po+c,:],pmask,po==0 and c>1).reshape(1,c,-1)
                groups=(dout,pout) if not pad else (dout,pout,dout.new_zeros((1,pad,dout.shape[-1])))
                hidden=residual+attn.o_proj(torch.cat(groups,dim=1))
                residual=hidden
                hidden=residual+layer.mlp(layer.post_attention_layernorm(hidden))
            hidden=model.model.norm(hidden)
            logits=model.lm_head(hidden.index_select(1,lindex))[0]
            # Preserve ordinary argmax tie-breaking, not topk's index order.
            device_ids=logits.argmax(dim=-1)
            tokens=device_ids.tolist()
            margins=top_two_margin(logits).tolist()
            result=HybridResult(tokens[:b],margins[:b],tokens[b] if final else None,
                                margins[b] if final else None,real,physical,device_ids)
            # Commit lengths only after every layer and host result succeeds.
            for seg in segments:
                cache.seq_lens[seg.slot]=seg.old_length+seg.query_length
            return result
        finally:
            cache.in_forward=False
