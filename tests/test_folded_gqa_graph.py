"""Folded GQA math/layout, real CUDA graph smoke test and dispatch guards."""
import unittest
from types import SimpleNamespace
try:
    import torch
    from src.execution.folded_gqa_graph import folded_attention,FoldedRouter,capture_folded
    from src.execution.grouped_decode_graph import ExtendedDecodeBank
    from src.execution.extended_prefill_graph import ExtendedPrefillGraphBank,PrefillView
    from src.kv_cache import StaticKVCacheManager
    from src.cuda_graph_decoder import CUDAGraphDecoder
    from tests.test_exact_verify_graph import shared_pool
except ImportError:torch=None

@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class FoldedTests(unittest.TestCase):
    def test_head_mapping_and_mask(self):
        torch.manual_seed(21)
        q=torch.randn(3,12,1,8)
        k=torch.randn(3,2,80,8);v=torch.randn_like(k)
        mask=torch.arange(80)[None,None,None,:]<=torch.tensor([0,18,79])[:,None,None,None]
        z,_=folded_attention(None,q,k,v,mask,scaling=.25)
        ref=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(6,dim=1),
            v.repeat_interleave(6,dim=1),attn_mask=mask,scale=.25).transpose(1,2)
        torch.testing.assert_close(z,ref,atol=1e-5,rtol=1e-5)
        self.assertEqual(z.shape,(3,1,12,8))
        with self.assertRaises(RuntimeError):folded_attention(None,q,k,v,mask,is_causal=True)
        with self.assertRaises(RuntimeError):folded_attention(None,q.expand(-1,-1,2,-1),k,v,mask)
    def test_router_authority(self):
        class Stub:
            def __init__(self,name):
                self.name=name;self.cache=SimpleNamespace(get_seq_length=lambda s:128 if s==3 else 770)
            def decode_batch(self,r,*,return_margins=False):return self.name,return_margins
        ref=Stub('reference');router=FoldedRouter(ref,{256:Stub('base')},{(1,1):Stub('group')},
            {'uniform:800':Stub('folded')},{'group:1:1':'uniform:800'})
        r=[SimpleNamespace(kv_slot_id=s) for s in (7,3)]
        self.assertEqual(router.decode_batch(r),('folded',False))
        self.assertEqual(router.decode_batch(r,return_margins=True),('reference',True))
        self.assertIsNone(router.last_choice)
        self.assertEqual(router.decode_batch(r[1:]),('base',False))
    def test_cuda_capture(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        from transformers import Qwen2Config,Qwen2ForCausalLM
        config=Qwen2Config(vocab_size=32,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024,layer_types=['full_attention']*2)
        config._attn_implementation='sdpa'
        model=Qwen2ForCausalLM(config).eval().cuda().half()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
        cache=StaticKVCacheManager(config,max_active=8,max_seq_len=840,dtype=torch.float16,device='cuda')
        ref=CUDAGraphDecoder(model,cache);cache.reset(zero_buffers=True)
        pre=ExtendedPrefillGraphBank(model,cache,[(16,256,False),(528,240,True)])
        bank=ExtendedDecodeBank(model,cache,pre,[256],[],[(1,1)])
        graphs={}
        try:
            graphs=capture_folded(model,cache,bank,['uniform:256','group:1:1','uniform:800'])
            view=PrefillView(pre,[(16,256,False)])
            self.assertFalse(view.supports((528,240,True)))
            slot=cache.allocate();cache.seq_lens[slot]=16
            view.replay(torch.ones((1,256),dtype=torch.long,device='cuda'),slot,(16,256,False))
            self.assertEqual(cache.seq_lens[slot],272)
            for name,slots,lengths in [('uniform:256',[6,1],[128,200]),('group:1:1',[7,3],[770,128]),('uniform:800',[4,0],[128,770])]:
                cache.reset(zero_buffers=True)
                for _ in range(8):cache.allocate()
                requests=[SimpleNamespace(kv_slot_id=s,prompt_ids=[1]*n,emitted_count=1,prefill_done=True,
                    is_finished=False,last_token=torch.tensor([[s+5]],device='cuda')) for s,n in zip(slots,lengths)]
                for r,n in zip(requests,lengths):cache.seq_lens[r.kv_slot_id]=n
                init=list(cache.seq_lens);tokens=[r.last_token for r in requests]
                expected=ref.decode_batch(requests);rk=cache.k_cache[...,:839,:].clone();rv=cache.v_cache[...,:839,:].clone()
                cache.k_cache.zero_();cache.v_cache.zero_();cache.seq_lens[:]=init
                for r,t in zip(requests,tokens):r.last_token=t
                got=graphs[name].decode_batch(requests)
                self.assertEqual(got,expected)
                self.assertTrue(torch.equal(cache.k_cache[...,:839,:],rk))
                self.assertTrue(torch.equal(cache.v_cache[...,:839,:],rv))
                first=requests[0].last_token;saved=first.clone()
                for r in requests:r.emitted_count+=1
                graphs[name].decode_batch(requests)
                self.assertTrue(torch.equal(first,saved))
        finally:
            for g in graphs.values():g.close()
            bank.close();pre.close();ref.close()

if __name__=='__main__':unittest.main()
