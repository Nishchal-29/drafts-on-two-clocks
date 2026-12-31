"""Grouped SDPA gather/scatter, inactive rows, CUDA capture and Stage-A routing."""
import unittest
from types import SimpleNamespace
try:
    import torch
    import torch.nn.functional as F
    from src.execution.grouped_decode_graph import grouped_attention_forward,ExtendedRouter,ExtendedDecodeBank
    from src.cuda_graph_decoder import CUDAGraphDecoder
    from tests.test_bucketed_decode_graph import cache_for
    from tests.test_exact_verify_graph import shared_pool
except ImportError: torch=None

@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class GroupedDecodeTests(unittest.TestCase):
    def test_grouped_sdpa_cpu_permuted_slots(self):
        torch.manual_seed(1)
        q=torch.randn(8,2,1,8)
        k=torch.randn(8,2,800,8);v=torch.randn_like(k)
        pos=torch.tensor([770,10,799,839,255,839,700,839])
        mask=torch.arange(800)[None,None,None,:]<=pos[:,None,None,None]
        groups=(torch.tensor([4,1]),torch.tensor([6,0,2]))
        def original(module,q,k,v,m,*args,**kwargs):
            return F.scaled_dot_product_attention(q,k,v,attn_mask=m).transpose(1,2).contiguous(),None
        z,_=grouped_attention_forward(original,None,q,k,v,mask,groups)
        z=z.transpose(1,2)
        for i in [4,1,6,0,2]:
            ref=F.scaled_dot_product_attention(q[i:i+1],k[i:i+1],v[i:i+1],attn_mask=mask[i:i+1])
            torch.testing.assert_close(z[i:i+1],ref,atol=1e-5,rtol=1e-5)
        self.assertTrue(torch.equal(z[[3,5,7]],torch.zeros_like(z[[3,5,7]])))
    def test_router_preserves_stage_a(self):
        class Stub:
            def __init__(self,name):
                self.name=name;self.cache=SimpleNamespace(get_seq_length=lambda s:128 if s==3 else 770)
            def decode_batch(self,r,*,return_margins=False):return self.name,return_margins
        ref=Stub('reference');router=ExtendedRouter(ref,{800:Stub('uniform')},{(1,1):Stub('grouped')})
        r=[SimpleNamespace(kv_slot_id=s) for s in (7,3)]
        self.assertEqual(router.decode_batch(r),('grouped',False))
        self.assertEqual(router.decode_batch(r,return_margins=True),('reference',True))
        self.assertEqual(router.decode_batch(r[:1]),('uniform',False))
    def test_cuda_graph_real_sdpa_and_owned_outputs(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        from transformers import Qwen2Config,Qwen2ForCausalLM
        config=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=1024,
            layer_types=['full_attention']*2)
        config._attn_implementation='sdpa'
        model=Qwen2ForCausalLM(config).eval().cuda().half()
        # Controlled exact smoke test for the graph and dynamic slot indices.
        # Real nonzero FP16 numerics are qualified by the matched model probes.
        with torch.no_grad():
            for param in model.parameters():param.zero_()
        cache=cache_for('cuda');ref=CUDAGraphDecoder(model,cache)
        cache.reset(zero_buffers=True)
        bank=ExtendedDecodeBank(model,cache,shared_pool(model,cache),[544,576,800],[],[(2,2)])
        try:
            for _ in range(8):cache.allocate()
            for slots in ([7,1,3,0],[6,4,0,2]):
                lengths=[128,770,200,780]
                cache.reset(zero_buffers=True)
                for _ in range(8):cache.allocate()
                requests=[SimpleNamespace(kv_slot_id=s,prompt_ids=[1]*n,emitted_count=1,prefill_done=True,
                    is_finished=False,last_token=torch.tensor([[s+5]],device='cuda')) for s,n in zip(slots,lengths)]
                for r,n in zip(requests,lengths):cache.seq_lens[r.kv_slot_id]=n
                init=list(cache.seq_lens);tokens=[r.last_token for r in requests]
                expected=ref.decode_batch(requests);rk=cache.k_cache[...,:839,:].clone();rv=cache.v_cache[...,:839,:].clone()
                cache.k_cache.zero_();cache.v_cache.zero_();cache.seq_lens[:]=init
                for r,t in zip(requests,tokens):r.last_token=t
                got=bank.groups[(2,2)].decode_batch(requests)
                self.assertEqual(got,expected)
                self.assertTrue(torch.equal(cache.k_cache[...,:839,:],rk))
                self.assertTrue(torch.equal(cache.v_cache[...,:839,:],rv))
                self.assertEqual(cache.seq_lens,[n+int(i in slots) for i,n in enumerate(init)])
                first=requests[0].last_token;saved=first.clone()
                for r in requests:r.emitted_count+=1
                bank.groups[(2,2)].decode_batch(requests)
                self.assertTrue(torch.equal(first,saved))
        finally:bank.close();ref.close()

if __name__=='__main__':unittest.main()
