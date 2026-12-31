"""CPU adapter and real CUDA capture smoke tests for extent-only Q1."""
import unittest
from types import SimpleNamespace
try:
    import torch
    from src.kv_cache import StaticKVCacheManager
    from src.cuda_graph_decoder import CUDAGraphDecoder
    from src.execution.bucketed_decode_graph import BucketSlotCache,BucketRouter
    from src.execution.exact_verify_graph import SharedDecodeBank
except ImportError: torch=None

def cache_for(device):
    return StaticKVCacheManager(SimpleNamespace(num_hidden_layers=2,num_key_value_heads=2,head_dim=8,
        hidden_size=16,num_attention_heads=2),max_active=8,max_seq_len=840,dtype=torch.float16,device=device)

@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class BucketDecodeTests(unittest.TestCase):
    def test_live_stride_and_dummy_scatter(self):
        c=cache_for('cpu'); pos=torch.tensor([127,839,16,839,839,839,839,839])
        idx=pos[:,None,None,None].expand(8,2,1,8).clone()
        adapter=BucketSlotCache(c,idx,128)
        state=torch.arange(8,dtype=torch.float16)[:,None,None,None].expand(8,2,1,8)
        for layer in range(2):
            k,v=adapter.update(state,-state,layer)
            self.assertEqual(k.shape,(8,2,128,8))
            self.assertEqual(k.stride(),c.k_cache[layer,:,:,:128,:].stride())
            self.assertEqual(k.data_ptr(),c.k_cache[layer].data_ptr())
            self.assertEqual(c.k_cache[layer,2,0,16,0].item(),2.)
            self.assertEqual(c.k_cache[layer,7,0,839,0].item(),7.)
            self.assertEqual(c.k_cache[layer,7,0,127,0].item(),0.)
    def test_router_never_buckets_stage_a(self):
        class Stub:
            def __init__(self,label): self.label=label; self.cache=SimpleNamespace(get_seq_length=lambda _:128)
            def decode_batch(self,r,*,return_margins=False): return self.label,return_margins
        ref=Stub('frozen'); router=BucketRouter(ref,{256:Stub('bucket')})
        r=[SimpleNamespace(kv_slot_id=0)]
        self.assertEqual(router.decode_batch(r),('bucket',False))
        self.assertEqual(router.decode_batch(r,return_margins=True),('frozen',True))
    def test_cuda_q1_parity_and_replay(self):
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        from tests.test_exact_verify_graph import tiny_model,shared_pool
        model=tiny_model().cuda().eval();cache=cache_for('cuda'); ref=CUDAGraphDecoder(model,cache)
        cache.reset(zero_buffers=True)
        bank=SharedDecodeBank(model,cache,shared_pool(model,cache),[128,256],[])
        try:
            slots=[cache.allocate() for _ in range(3)]
            requests=[SimpleNamespace(kv_slot_id=s,prompt_ids=[1]*n,emitted_count=1,prefill_done=True,is_finished=False,
                last_token=torch.tensor([[s+5]],device='cuda')) for s,n in ((slots[0],16),(slots[2],100))]
            for r in requests:cache.seq_lens[r.kv_slot_id]=len(r.prompt_ids)
            init=list(cache.seq_lens);tokens=[r.last_token for r in requests]
            expected=ref.decode_batch(requests); k=cache.k_cache[...,:839,:].clone();v=cache.v_cache[...,:839,:].clone()
            cache.k_cache.zero_();cache.v_cache.zero_();cache.seq_lens[:]=init
            for r,t in zip(requests,tokens):r.last_token=t
            got=bank.q1[128].decode_batch(requests)
            self.assertEqual(expected,got)
            self.assertTrue(torch.equal(cache.k_cache[...,:839,:],k));self.assertTrue(torch.equal(cache.v_cache[...,:839,:],v))
            first=requests[0].last_token; saved=first.clone()
            for r in requests:r.emitted_count+=1
            bank.q1[256].decode_batch(requests)
            self.assertTrue(torch.equal(first,saved))
            self.assertEqual(cache.seq_lens[1],0)
        finally: bank.close();ref.close()

if __name__=='__main__': unittest.main()
