"""F.12 compact ownership and CUDA replay smoke tests."""
import unittest
from types import SimpleNamespace
try:
    import torch
    from src.execution.f12_graph_bank import RuntimeBank,RetiredRoute
    from src.execution.f12_policy import BASE,CANDIDATE
    from src.execution.folded_gqa_graph import FoldedRouter
    from src.kv_cache import StaticKVCacheManager
    from src.cuda_graph_decoder import CUDAGraphDecoder
except ImportError:torch=None

@unittest.skipIf(torch is None,'Requires pinned torch/transformers')
class F12GraphTests(unittest.TestCase):
    def test_retired_route_fails_closed(self):
        stub=RetiredRoute('q1:256','uniform:256')
        with self.assertRaises(RuntimeError):stub.decode_batch([])

    def test_cuda_compact_and_restricted_view(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        from transformers import Qwen2Config,Qwen2ForCausalLM
        cfg=Qwen2Config(vocab_size=32,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024,layer_types=['full_attention']*2)
        cfg._attn_implementation='sdpa'
        model=Qwen2ForCausalLM(cfg).eval().cuda().half()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
        cache=StaticKVCacheManager(cfg,max_active=8,max_seq_len=840,dtype=torch.float16,device='cuda')
        ref=CUDAGraphDecoder(model,cache)
        cache.reset(zero_buffers=True)
        plan=dict(base_prefills=[[0,128,False]],prefills=[[0,128,False],[16,256,False]],
            base_verify=[[2,5,150,'gather']],verify=[[2,5,150,'gather'],[2,5,160,'gather']],
            q1_keys=[256],group_keys=[[1,1]],retired_q1=[256],retired_groups=[[1,1]],
            folded={'q1:256':'uniform:256','group:1:1':'uniform:800'},folded_graphs=['uniform:256','uniform:800'])
        bank=None
        try:
            bank=RuntimeBank(model,cache,plan)
            self.assertEqual(bank.inventory()['graph_count'],6)
            self.assertEqual(bank.inventory()['legacy_q1'],0)
            self.assertEqual(bank.inventory()['legacy_groups'],0)
            ps,bs=bank.view(BASE);pc,bc=bank.view(CANDIDATE)
            self.assertFalse(ps.supports((16,256,False)));self.assertTrue(pc.supports((16,256,False)))
            self.assertNotIn((2,5,160,'gather'),bs.verify);self.assertIn((2,5,160,'gather'),bc.verify)
            self.assertIsInstance(bc.q1[256],RetiredRoute)
            router=FoldedRouter(ref,bc.q1,bc.groups,bank.graphs,plan['folded'])
            for _ in range(8):cache.allocate()
            cache.seq_lens[6]=128;cache.seq_lens[1]=200
            reqs=[SimpleNamespace(kv_slot_id=s,prompt_ids=[1]*cache.seq_lens[s],emitted_count=1,prefill_done=True,
                is_finished=False,last_token=torch.tensor([[5]],device='cuda')) for s in (6,1)]
            self.assertEqual(router.decode_batch(reqs),[0,0])
            self.assertEqual(router.last_choice,'uniform:256')
            cache.seq_lens[6]=145;cache.seq_lens[1]=155
            pred,ids,margins,q=bc.verify[(2,5,160,'gather')].replay([[1]*5,[2]*5],[6,1],guarded=True)
            self.assertEqual(ids,[[0]*5,[0]*5]);self.assertEqual(q,5)
            self.assertEqual([cache.seq_lens[s] for s in (6,1)],[150,160])
        finally:
            if bank is not None:bank.close()
            ref.close()

if __name__=='__main__':unittest.main()
