"""Experimental, synchronous cold-prefill-only SDPA substitution.

No model/global configuration is changed permanently. KV expansion is after
the model's cache update, so the physical KV cache still has two heads.
The scope must be used only for one ordinary eager cold prefill; never wrap
decode, graph capture/replay, verification, or reference-oracle execution.
"""
from contextlib import contextmanager
from unittest.mock import patch

ORIGINAL='cold-original'
EXPAND='cold-expand-causal'
REPEAT='cold-repeat-causal'
MASK='cold-repeat-mask'
ARMS=(ORIGINAL,EXPAND,REPEAT,MASK)


def expand_kv(tensor, heads, arm):
    """Preserve the grouping order [kv0]*groups + [kv1]*groups + ... .

    A flat 2->12 head dimension cannot be a zero-copy stride-0 view. The
    expand+reshape arm may materialize; report actual storage aliasing rather
    than claiming this is zero-copy. The 5D grouped view is only intermediate.
    """
    b,h,n,d=tensor.shape
    if h<1 or heads%h: raise ValueError('nonintegral GQA groups')
    groups=heads//h
    if arm==EXPAND:
        return tensor.unsqueeze(2).expand(b,h,groups,n,d).reshape(b,heads,n,d)
    if arm in (REPEAT,MASK):
        return tensor.repeat_interleave(groups,dim=1).contiguous()
    raise ValueError(arm)


def cold_eligible(old,q):
    return old==0 and q>1


@contextmanager
def cold_sdpa_scope(arm, q_len, *, expected_layers, capture=False):
    """Use the native SDPA dispatcher; enforce exact cold GQA shape contract.

    Original calls are untouched even in the diagnostic tap. Candidate arms
    require the pinned Qwen head layout and causal semantics, and fail if the
    expected number of layers is not observed. No silent fallback to another
    arm. Capture metadata only in diagnostic runs, never in timed forwards.
    """
    import torch
    import torch.nn.functional as F
    if arm not in ARMS or q_len<=1: raise ValueError('invalid cold SDPA scope')
    original=F.scaled_dot_product_attention
    info=dict(calls=0,changed_calls=0,layouts=[])
    mask=None

    def wrapped(query,key,value,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        nonlocal mask
        info['calls']+=1
        if arm!=ORIGINAL and (query.ndim!=4 or key.ndim!=4 or value.shape!=key.shape or query.shape[0]!=1 or
            query.shape[1]!=12 or key.shape[1]!=2 or query.shape[2]!=q_len or key.shape[2]!=q_len or
            query.shape[-1]!=128 or key.shape[-1]!=128 or attn_mask is not None or not is_causal or
            not enable_gqa or dropout_p!=0.):
            raise RuntimeError('unexpected pinned cold GQA SDPA layout or semantics')
        old_key,old_value=key,value
        if arm!=ORIGINAL:
            key=expand_kv(key,query.shape[1],arm); value=expand_kv(value,query.shape[1],arm)
            enable_gqa=False
            if arm==MASK:
                if mask is None:
                    pos=torch.arange(q_len,device=query.device)
                    mask=(pos[None,:]<=pos[:,None]).reshape(1,1,q_len,q_len)
                attn_mask=mask; is_causal=False
            info['changed_calls']+=1
        if capture:
            info['layouts'].append(dict(query=list(query.shape),original_key=list(old_key.shape),key=list(key.shape),
                key_stride=list(key.stride()),value_stride=list(value.stride()),key_contiguous=key.is_contiguous(),
                key_aliases_original=key.untyped_storage().data_ptr()==old_key.untyped_storage().data_ptr(),
                value_aliases_original=value.untyped_storage().data_ptr()==old_value.untyped_storage().data_ptr(),
                mask=None if attn_mask is None else list(attn_mask.shape),
                mask_dtype=None if attn_mask is None else str(attn_mask.dtype),is_causal=bool(is_causal),enable_gqa=bool(enable_gqa)))
        return original(query,key,value,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,scale=scale,enable_gqa=enable_gqa)

    with patch.object(F,'scaled_dot_product_attention',wrapped):
        yield info
    if info['calls']!=expected_layers or (arm!=ORIGINAL and info['changed_calls']!=expected_layers):
        raise RuntimeError(f"cold SDPA exposure mismatch: observed {info['calls']}, changed {info['changed_calls']}, expected {expected_layers}")
