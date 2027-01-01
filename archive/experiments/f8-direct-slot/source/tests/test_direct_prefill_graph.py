"""Direct-slot adapter CPU checks and small shared-pool CUDA replay test."""
import unittest
from types import SimpleNamespace

try:
    import torch
    from src.kv_cache import StaticKVCacheManager
    from src.execution.prefill_graph import PrefillGraphBank
    from src.execution.direct_prefill_graph import DirectPrefillCache, DirectPrefillGraphBank, CombinedPrefillBank
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class DirectPrefillGraphTests(unittest.TestCase):
    def cache(self,device):
        config=SimpleNamespace(num_hidden_layers=2,num_key_value_heads=2,head_dim=8,
                               hidden_size=16,num_attention_heads=2)
        return StaticKVCacheManager(config,max_active=3,max_seq_len=384,dtype=torch.float16,device=device)

    def test_direct_alias_exact_stride_and_slot_only(self):
        cache=self.cache('cpu')
        cache.k_cache.copy_(torch.randn_like(cache.k_cache)); cache.v_cache.copy_(torch.randn_like(cache.v_cache))
        expected_k=cache.k_cache.clone(); expected_v=cache.v_cache.clone()
        for slot,old,q in ((2,16,128),(0,0,128),(1,128,64)):
            adapter=DirectPrefillCache(cache,slot,old,q)
            states=torch.randn((1,2,q,8),dtype=torch.float16)
            for layer in range(2):
                expected_k[layer,slot,:,old:old+q].copy_(states[0])
                expected_v[layer,slot,:,old:old+q].copy_(-states[0])
                k,v=adapter.update(states,-states,layer)
                view=cache.k_cache[layer,slot:slot+1,:,:old+q,:]
                self.assertEqual(k.stride(),view.stride())
                self.assertEqual(k.data_ptr(),view.data_ptr())
                self.assertTrue(torch.equal(k,expected_k[layer,slot:slot+1,:,:old+q,:]))
                self.assertTrue(torch.equal(v,expected_v[layer,slot:slot+1,:,:old+q,:]))
            self.assertTrue(torch.equal(cache.k_cache,expected_k))
            self.assertTrue(torch.equal(cache.v_cache,expected_v))

    def test_invalid_plan_rejected_before_cuda(self):
        cache=self.cache('cpu'); model=SimpleNamespace(training=False)
        for keys,slots in [([(0,16,True)],[0,0]), ([(380,16,True)],[0]), ([(0,16,True)],[3])]:
            with self.assertRaises(ValueError): DirectPrefillGraphBank(model,cache,keys,slots=slots)

    def test_shared_pool_arbitrary_replay_order_and_owned_tokens(self):
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        class TinyBody(torch.nn.Module):
            def forward(self,input_ids,position_ids,past_key_values,**_):
                states=(input_ids+position_ids).to(torch.float16)[:,None,:,None].expand(1,2,-1,8).contiguous()
                for layer in range(2): past_key_values.update(states+layer,-states-layer,layer)
                return SimpleNamespace(last_hidden_state=states)
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.model=TinyBody()
            def forward(self,logits_to_keep,**kw):
                self.model(**kw)
                logits=(kw['input_ids'][:,-1:,None]%32==torch.arange(32,device=kw['input_ids'].device)).half()
                return SimpleNamespace(logits=logits)
        cache=self.cache('cuda'); model=TinyModel().cuda().eval()
        short=PrefillGraphBank(model,cache,[(0,128,True)],warmups=1); direct=None
        try:
            direct=DirectPrefillGraphBank(model,cache,[(128,16,True),(0,16,False)],shared_bank=short,warmups=1)
            self.assertEqual(short.pool,direct.pool)
            self.assertEqual(direct.memory['staging_mib'],0.)
            mixed=CombinedPrefillBank(short,direct)
            a,b,c=[cache.allocate() for _ in range(3)]
            x=torch.full((1,128),7,device='cuda',dtype=torch.long)
            y=torch.full((1,16),13,device='cuda',dtype=torch.long)
            first=mixed.replay(x,a,(0,128,True))
            self.assertIsNone(mixed.replay(y,c,(0,16,False)))
            next_token=mixed.replay(y,a,(128,16,True))
            self.assertEqual(next_token.item(),13)
            self.assertEqual(first.item(),7)
            self.assertEqual(cache.seq_lens,[144,0,16])
            self.assertEqual(cache.k_cache[0,a,0,128,0].item(),141.)
            self.assertEqual(cache.k_cache[0,c,0,0,0].item(),13.)
            self.assertEqual(cache.k_cache[0,b,0,0,0].item(),0.)
            self.assertEqual(mixed.route((128,16,True),a),'direct')
            self.assertEqual(mixed.route((0,128,True),b),'short')
            self.assertEqual(mixed.route((0,32,True),b),'eager')
            mixed.replay(x,b,(0,128,True))
            again=mixed.replay(torch.full_like(y,17),b,(128,16,True))
            self.assertEqual(again.item(),17); self.assertEqual(next_token.item(),13)
            with self.assertRaises(RuntimeError): direct.replay(y,a,(128,16,True))
        finally:
            if direct is not None: direct.close()
            short.close()


if __name__=='__main__': unittest.main()
