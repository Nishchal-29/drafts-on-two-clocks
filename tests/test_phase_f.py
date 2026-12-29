"""CPU tensor tests for F.1/F.2; pinned Qwen exactness is a separate T4 gate."""
import unittest
from types import SimpleNamespace

import torch

from src.execution.batched_prefix import BatchedPrefixCache
from src.execution.fused_projections import ProjectionGroup, FusionRuntime
from src.execution.phase_f_config import Options
from src.prefix_cache import InReplayPrefixCache
from src.phase_f import PhaseFExecutor, PhaseFEngine
from src.static_request import StaticRequestState
from tests.test_phase_b import FakeExecutor, req


class TestPrefixBatchCPU(unittest.TestCase):
    def test_copy_and_restore_parity(self):
        def pool():
            return InReplayPrefixCache(2, 2, 8, block_size=16, max_blocks=6, dtype=torch.float32, device='cpu')
        baseline, improved = pool(), BatchedPrefixCache.adopt(pool())
        k = torch.arange(2*3*2*96*8, dtype=torch.float32).reshape(2, 3, 2, 96, 8)
        mgr = SimpleNamespace(k_cache=k, v_cache=-k, seq_lens=[65, 65, 0])
        mgr.get_seq_length = lambda slot: mgr.seq_lens[slot]
        prompt = list(range(65))
        for slot, ids, end in [(0, prompt, 19), (0, prompt, 65), (1, prompt[:35]+[100]*30, 65)]:
            baseline.insert_from_slot(mgr, slot, ids, end)
            improved.insert_from_slot(mgr, slot, ids, end)
            self.assertEqual(baseline.children, improved.children)
            self.assertEqual(baseline.num_blocks, improved.num_blocks)
            n = baseline.num_blocks
            self.assertTrue(torch.equal(baseline.k_pool[:n], improved.k_pool[:n]))
            self.assertTrue(torch.equal(baseline.v_pool[:n], improved.v_pool[:n]))
        blocks, n = improved.match(prompt)
        improved.restore_to_slot(mgr, 2, blocks)
        self.assertEqual(mgr.seq_lens[2], n)
        self.assertTrue(torch.equal(mgr.k_cache[:, 2, :, :n], mgr.k_cache[:, 0, :, :n]))
        self.assertLess(improved.copy_operations, 2*improved.num_blocks)


class Pair(torch.nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.a = torch.nn.Linear(8, 8, bias=bias)
        self.b = torch.nn.Linear(8, 4, bias=bias)

    def forward(self, x):
        return self.a(x), self.b(x)


class TestFusionCPU(unittest.TestCase):
    def test_views_bias_reference_and_fused(self):
        for bias in (True, False):
            owner = Pair(bias).eval()
            x = torch.randn(2, 3, 8)
            expected = owner(x)
            weights = [m.weight.detach().clone() for m in (owner.a, owner.b)]
            group = ProjectionGroup(owner, ('a', 'b'))
            self.assertTrue(group.assert_shared_storage())
            for orig, module in zip(weights, (owner.a, owner.b), strict=True):
                self.assertTrue(torch.equal(orig, module.weight))
            for a, b in zip(owner(x), expected, strict=True):
                torch.testing.assert_close(a, b)
            group.enabled = False
            for a, b in zip(owner(x), expected, strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertIsNone(group._outputs)

    def test_reference_switch_restored_on_exception(self):
        owner = Pair()
        group = ProjectionGroup(owner, ('a', 'b'))
        runtime = FusionRuntime.__new__(FusionRuntime)
        runtime.groups = [group]
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with runtime.unfused():
                self.assertFalse(group.enabled)
                raise RuntimeError('intentional')
        self.assertTrue(group.enabled)

    def test_failed_forward_releases_activations(self):
        class Bad(Pair):
            def forward(self, x):
                self.a(x)
                raise RuntimeError('failure')
        group = ProjectionGroup(Bad(), ('a', 'b'))
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            group.owner(torch.ones(1, 8))
        self.assertIsNone(group._outputs)
        self.assertIsNone(group._input)


class TinyTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(layer_types=['full_attention'], num_hidden_layers=1,
            num_kv_heads=1, num_key_value_heads=1, num_attention_heads=1, hidden_size=2, head_dim=2, vocab_size=64)
        self.kept = []

    def forward(self, input_ids, past_key_values, logits_to_keep=0, **kwargs):
        self.kept.append(logits_to_keep)
        kv = input_ids[:, None, :, None].expand(-1, 1, -1, 2).float()
        past_key_values.update(kv, kv, 0)
        ids = input_ids[:, -logits_to_keep:] if logits_to_keep else input_ids
        logits = torch.zeros(*ids.shape, 64)
        logits.scatter_(2, ((ids+1) % 64).unsqueeze(-1), 1.)
        return SimpleNamespace(logits=logits)


class TestSelectiveCPU(unittest.TestCase):
    def test_final_and_verifier_rows(self):
        target = TinyTarget()
        context = SimpleNamespace(target=target, device='cpu', max_active=2)
        runtime = FusionRuntime.__new__(FusionRuntime)
        runtime.groups = []
        runtime.mode = 'none'
        ex = PhaseFExecutor(context, Options(selective_logits=True), runtime, use_cuda_graph=False)
        r = StaticRequestState('a', 0, [1, 2, 3, 4, 5], 8, kv_slot_id=ex.cache.allocate())
        self.assertEqual(ex.prefill_chunk(r, 5), 6)
        self.assertEqual(target.kept, [1])
        self.assertEqual(ex.cache.get_seq_length(r.kv_slot_id), 5)
        self.assertEqual(ex.final_prefill_logits_avoided, 4)
        _, ids, _, _ = ex._verify_forward([[6, 7, 8]], [r.kv_slot_id], guarded=False)
        self.assertEqual(ids, [[7, 8, 9]])
        self.assertEqual(target.kept, [1, 0])


class TestEarlyPrefillCPU(unittest.TestCase):
    def test_token_budget_one_emit_before_copy_and_release(self):
        engine = PhaseFEngine(SimpleNamespace(max_active=1), Options(emit_before_copy=True),
                              None, _executor=FakeExecutor(1), prefix_cache=False)
        events = []
        def publish(cache, slot, prompt, end):
            self.assertEqual(cache.get_seq_length(slot), end)
            events.append(('copy', slot))
        engine.prefix_cache = SimpleNamespace(match=lambda ids: ([], 0), insert_from_slot=publish)
        engine.step([req('a', 17, 1), req('b', 1, 1)], lambda rid,t: events.append(('emit', rid, t)))
        self.assertEqual(events, [('emit', 'a', 0), ('copy', 0)])
        self.assertEqual(engine.cache.lengths, {})
        engine.step([], lambda rid,t: events.append(('emit', rid, t)))
        self.assertEqual(events[-2:], [('emit', 'b', 0), ('copy', 0)])
        self.assertFalse(engine.has_work)
        self.assertEqual(engine.early_prefill_emits, 2)


if __name__ == '__main__':
    unittest.main()
