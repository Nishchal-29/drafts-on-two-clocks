"""CPU tiny-Qwen tensor tests. T4 FP16 exactness requires phase_f3_probe.py."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from src.kv_cache import StaticKVCacheManager
from src.static_executor import StaticModelExecutor
from src.static_request import StaticRequestState
from src.execution.hybrid_executor import HybridExecutor


class TestHybridExecutorCPU(unittest.TestCase):
    @torch.inference_mode()
    def setup_case(self):
        torch.manual_seed(52)
        config=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                           num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,
                           layer_types=['full_attention','full_attention'],attention_dropout=0.)
        config._attn_implementation='sdpa'
        model=Qwen2ForCausalLM(config).eval()
        cache=StaticKVCacheManager(config,max_active=8,max_seq_len=64,dtype=torch.float32,device='cpu')
        ex=StaticModelExecutor(SimpleNamespace(target=model,device='cpu',max_active=8),cache_manager=cache)
        slots=[cache.allocate() for _ in range(3)]
        dec=[StaticRequestState('a',0,[1,3,5,7],5,kv_slot_id=slots[0]),
             StaticRequestState('b',0,[2,4,6,8,10,12],5,kv_slot_id=slots[2])]
        for r in dec:
            token=ex.prefill_chunk(r,len(r.prompt_ids));r.emitted_count=1;r.output_ids=[token]
        pre=StaticRequestState('p',0,list(range(13,23)),5,kv_slot_id=slots[1])
        ex.prefill_chunk(pre,3)
        return ex,HybridExecutor(model,cache),dec,pre

    @torch.inference_mode()
    def check_forward(self,pad,final):
        ex,hybrid,dec,pre=self.setup_case(); cache=ex.cache
        old={r.kv_slot_id:cache.get_seq_length(r.kv_slot_id) for r in [*dec,pre]}
        start_k,start_v=cache.k_cache.clone(),cache.v_cache.clone()
        c=7 if final else 4
        logits=ex._forward(torch.cat([r.last_token for r in dec],dim=0),[r.kv_slot_id for r in dec])
        dec_pred=logits[:,0,:].argmax(-1).tolist()
        p_logits=ex._forward(torch.tensor([pre.prompt_ids[3:3+c]]),[pre.kv_slot_id])
        pre_pred=int(p_logits[0,-1,:].argmax().item()) if final else None
        ref_k,ref_v=cache.k_cache.clone(),cache.v_cache.clone()
        for s,n in old.items():cache.rollback(s,n)
        cache.k_cache.copy_(start_k);cache.v_cache.copy_(start_v)
        real_attention=hybrid._attention
        with patch.object(hybrid,'_attention',wraps=real_attention) as attention:
            out=hybrid.forward(dec,pre,c,pad_to_8=pad)
            self.assertEqual(attention.call_count,2*cache.num_layers)
        self.assertEqual(out.decode_ids,dec_pred)
        self.assertEqual(out.prefill_id,pre_pred)
        self.assertEqual(out.real_rows,2+c)
        self.assertEqual(out.physical_rows,((2+c+7)//8)*8 if pad else 2+c)
        # Caller metadata is untouched. The only changed cache positions are
        # the exact logical suffix, including non-contiguous decode slots.
        self.assertEqual(pre.prefill_offset,3)
        self.assertTrue(all(r.emitted_count==1 for r in dec))
        for t,before,ref in [(cache.k_cache,start_k,ref_k),(cache.v_cache,start_v,ref_v)]:
            for s in range(8):
                n=old.get(s,0);end=n+(c if s==pre.kv_slot_id else 1 if s in old else 0)
                self.assertTrue(torch.equal(t[:,s,:,:n,:],before[:,s,:,:n,:]))
                self.assertTrue(torch.equal(t[:,s,:,end:,:],before[:,s,:,end:,:]))
                torch.testing.assert_close(t[:,s,:,n:end,:],ref[:,s,:,n:end,:],atol=1e-5,rtol=1e-4)
        self.assertEqual(cache.seq_lens[:3],[old[0]+1,old[1]+c,old[2]+1])
        self.assertFalse(cache.in_forward)

    def test_unpadded_intermediate(self):self.check_forward(False,False)
    def test_padded_final(self):self.check_forward(True,True)
    def test_padded_intermediate(self):self.check_forward(True,False)
    def test_unpadded_final(self):self.check_forward(False,True)

    @torch.inference_mode()
    def test_failure_does_not_publish_lengths(self):
        ex,hybrid,dec,pre=self.setup_case();cache=ex.cache
        old=list(cache.seq_lens)
        before_k=cache.k_cache.clone();before_v=cache.v_cache.clone()
        real=hybrid._attention
        count=0
        def fail(*a,**kw):
            nonlocal count
            count+=1
            if count==3:raise RuntimeError('injected failure')
            return real(*a,**kw)
        with patch.object(hybrid,'_attention',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'injected failure'):
                hybrid.forward(dec,pre,4,pad_to_8=True)
        self.assertEqual(cache.seq_lens,old)
        self.assertFalse(cache.in_forward)
        for s,n in enumerate(old):
            self.assertTrue(torch.equal(cache.k_cache[:,s,:,:n,:],before_k[:,s,:,:n,:]))
            self.assertTrue(torch.equal(cache.v_cache[:,s,:,:n,:],before_v[:,s,:,:n,:]))
        # Valid prefix remains usable after partial failed writes.
        out=hybrid.forward(dec,pre,4,pad_to_8=True)
        self.assertEqual(len(out.decode_ids),2)

if __name__=='__main__':unittest.main()
