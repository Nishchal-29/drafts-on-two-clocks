"""Exact Q>1 gather/direct-slot tests, including owned outputs and rollback."""
import unittest
from types import SimpleNamespace
try:
    import torch
    from src.kv_cache import SlotCacheAdapter
    from src.execution.exact_verify_graph import ExactVerifyCache,SharedDecodeBank
    from src.speculative.numerics import top_two_margin
except ImportError: torch=None
from tests.test_bucketed_decode_graph import cache_for

def tiny_model():
    class Tiny(torch.nn.Module):
        def forward(self,input_ids,position_ids,attention_mask,past_key_values,**kw):
            s=(input_ids+position_ids).to(torch.float16)[:,None,:,None].expand(-1,2,-1,8).contiguous()
            for layer in range(2): past_key_values.update(s+layer,-s-layer,layer)
            winner=(input_ids+position_ids)%32
            logits=(winner[:,:,None]==torch.arange(32,device=input_ids.device)).half()*2
            return SimpleNamespace(logits=logits)
    return Tiny()
def shared_pool(model,cache):
    return SimpleNamespace(model=model,cache=cache,closed=False,pool=torch.cuda.graph_pool_handle(),
        stream=torch.cuda.Stream(),replay_stream=torch.cuda.current_stream())
@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class ExactVerifyTests(unittest.TestCase):
    def test_exact_cache_eager_layout(self):
        cache=cache_for('cpu')
        slots=[cache.allocate() for _ in range(5)]
        for chosen,old,q in [([4,1],[16,30],3),([3],[40],5)]:
            for s,o in zip(chosen,old): cache.seq_lens[s]=o
            cache.k_cache.fill_(.375);cache.v_cache.fill_(-.375)
            base_k=cache.k_cache.clone();base_v=cache.v_cache.clone()
            cache.begin_forward(chosen,q)
            positions=cache.write_positions.clone();end=max(old)+q; states=torch.randn(len(chosen),2,q,8,dtype=torch.float16)
            eager=[]
            for layer in range(2):
                k,v=cache.update(states,-states,layer);eager.append((k.clone(),v.clone()))
            cache.end_forward()
            expected_k=cache.k_cache.clone();expected_v=cache.v_cache.clone()
            cache.k_cache.copy_(base_k);cache.v_cache.copy_(base_v)
            from src.execution.f9_policy import verify_key
            adapter=ExactVerifyCache(cache,torch.tensor(chosen),positions,verify_key(chosen,old,q))
            for layer,(rk,rv) in enumerate(eager):
                k,v=adapter.update(states,-states,layer)
                self.assertTrue(torch.equal(k,rk));self.assertTrue(torch.equal(v,rv))
            self.assertTrue(torch.equal(cache.k_cache,expected_k));self.assertTrue(torch.equal(cache.v_cache,expected_v))
    def test_cuda_exact_verify_and_rollback(self):
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        cache=cache_for('cuda');model=tiny_model().cuda().eval()
        bank=SharedDecodeBank(model,cache,shared_pool(model,cache),[128],[(2,5,45,'gather'),(1,3,23,'slot-1')])
        try:
            for _ in range(4):cache.allocate()
            slots=[3,0];old=[40,16];rows=[[1,2,3,4,5],[6,7,8,9,10]]
            for s,o in zip(slots,old):cache.seq_lens[s]=o
            cache.begin_forward(slots,5)
            out=model(input_ids=torch.tensor(rows,device='cuda'),position_ids=cache.write_positions,
                      attention_mask={'full_attention':cache.build_attention_mask()},past_key_values=SlotCacheAdapter(cache))
            expected=out.logits.argmax(-1).tolist();margins=top_two_margin(out.logits).tolist();cache.end_forward()
            k=cache.k_cache.clone();v=cache.v_cache.clone()
            cache.k_cache.zero_();cache.v_cache.zero_()
            for s,o in zip(slots,old):cache.seq_lens[s]=o
            pred,tokens,ms,q=bank.verify[(2,5,45,'gather')].replay(rows,slots,guarded=True)
            self.assertEqual((tokens,ms,q),(expected,margins,5))
            self.assertTrue(torch.equal(k,cache.k_cache));self.assertTrue(torch.equal(v,cache.v_cache))
            saved=pred.clone()
            for s,o in zip(slots,old):cache.rollback(s,o)
            cache.seq_lens[1]=20
            bank.verify[(1,3,23,'slot-1')].replay([[8,9,10]],[1],guarded=True)
            bank.verify[(2,5,45,'gather')].replay([[11]*5,[12]*5],slots,guarded=True)
            self.assertTrue(torch.equal(pred,saved));self.assertEqual(cache.seq_lens[:4],[21,23,0,45])
            with self.assertRaises(RuntimeError):bank.verify[(2,5,45,'gather')].replay(rows,slots,guarded=True)
        finally:bank.close()
if __name__=='__main__': unittest.main()
