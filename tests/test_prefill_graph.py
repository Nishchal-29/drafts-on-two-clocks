"""Adapter layout checks on CPU, actual tiny-graph replay on CUDA if present."""
import unittest
from types import SimpleNamespace

try:
    import torch
    from src.kv_cache import StaticKVCacheManager
    from src.execution.prefill_graph import PrefillGraphCache, PrefillGraphBank
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class PrefillGraphTests(unittest.TestCase):
    def cache(self,device):
        config=SimpleNamespace(num_hidden_layers=2,num_key_value_heads=2,head_dim=8,
                               hidden_size=16,num_attention_heads=2)
        return StaticKVCacheManager(config,max_active=3,max_seq_len=384,dtype=torch.float16,device=device)

    def test_adapter_exact_extent_stride_and_slot_isolation(self):
        cache=self.cache('cpu')
        cache.k_cache.copy_(torch.randn_like(cache.k_cache)); cache.v_cache.copy_(torch.randn_like(cache.v_cache))
        keys=cache.k_cache.clone(); values=cache.v_cache.clone()
        shape=(1,2,384,8)
        bank=SimpleNamespace(cache=cache,slot=torch.tensor([2]),staging_k=torch.empty(shape,dtype=torch.float16),
                             staging_v=torch.empty(shape,dtype=torch.float16))
        for slot,old,q in [(2,16,128),(0,0,128),(1,128,128)]:
            bank.slot.fill_(slot); adapter=PrefillGraphCache(bank,old,q)
            states=torch.randn((1,2,q,8),dtype=torch.float16)
            for layer in range(2):
                keys[layer,slot,:,old:old+q].copy_(states[0]); values[layer,slot,:,old:old+q].copy_(-states[0])
                k,v=adapter.update(states,-states,layer)
                expected=keys[layer,slot:slot+1,:,:old+q,:]
                self.assertEqual(k.stride(),expected.stride())
                self.assertTrue(torch.equal(k,expected))
                self.assertTrue(torch.equal(v,values[layer,slot:slot+1,:,:old+q,:]))
            self.assertTrue(torch.equal(cache.k_cache,keys)); self.assertTrue(torch.equal(cache.v_cache,values))

    def test_graph_pool_arbitrary_order_and_owned_token(self):
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        class TinyBody(torch.nn.Module):
            def forward(self,input_ids,position_ids,past_key_values,**_):
                states=(input_ids+position_ids).to(torch.float16)[:,None,:,None].expand(1,2,-1,8).contiguous()
                for layer in range(2):
                    past_key_values.update(states+layer,-states-layer,layer)
                return SimpleNamespace(last_hidden_state=states)
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.model=TinyBody()
            def forward(self,logits_to_keep,**kw):
                self.model(**kw)
                logits=(kw['input_ids'][:,-1:,None]%32==torch.arange(32,device=kw['input_ids'].device)).half()
                return SimpleNamespace(logits=logits)
        cache=self.cache('cuda'); model=TinyModel().cuda().eval()
        keys=[(0,128,True),(128,128,False),(0,128,False)]
        bank=PrefillGraphBank(model,cache,keys,warmups=1)
        try:
            a,b=cache.allocate(),cache.allocate()
            x=torch.full((1,128),7,device='cuda',dtype=torch.long)
            y=torch.full_like(x,13)
            first=bank.replay(x,a,keys[0]); bank.replay(y,b,keys[2]); bank.replay(y,a,keys[1])
            self.assertEqual(first.item(),7)
            self.assertEqual(cache.seq_lens,[256,128,0])
            self.assertEqual(cache.k_cache[0,a,0,128,0].item(),141.)
            self.assertEqual(cache.k_cache[0,b,0,0,0].item(),13.)
            self.assertEqual(cache.k_cache[1,a,0,0,0].item(),8.)
            cache.rollback(b,0)
            new_token=bank.replay(y,b,keys[0]); self.assertEqual(new_token.item(),13)
            self.assertEqual(first.item(),7)
            with self.assertRaises(RuntimeError): bank.replay(y,b,keys[0])
        finally:
            bank.close()


if __name__=='__main__': unittest.main()
