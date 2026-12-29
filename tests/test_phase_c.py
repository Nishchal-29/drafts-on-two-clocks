"""Unit tests (CPU) and Qwen2.5-1.5B exactness tests (CUDA) for InReplayPrefixCache."""
import unittest
import torch

from src.prefix_cache import InReplayPrefixCache

class FakeKVManager:
    """Minimal CPU stand-in for StaticKVCacheManager."""

    def __init__(self, num_layers=2, max_active=4, num_kv_heads=2, max_seq_len=128, head_dim=8):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.k_cache = torch.zeros(
            (num_layers, max_active, num_kv_heads, max_seq_len, head_dim),
            dtype=torch.float32,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.seq_lens = [0] * max_active


class TestPrefixCacheCPU(unittest.TestCase):
    def _make_cache(self, max_blocks=64):
        return InReplayPrefixCache(
            num_layers=2,
            num_kv_heads=2,
            head_dim=8,
            block_size=16,
            max_blocks=max_blocks,
            dtype=torch.float32,
            device="cpu",
        )

    def test_exact_duplicate_leaves_at_least_one_token_uncached(self):
        mgr = FakeKVManager()
        pc = self._make_cache()
        prompt = list(range(100, 164))  # 64 tokens = 4 full blocks

        # Populate slot 0 with deterministic KV values and insert
        mgr.k_cache[:, 0, :, :64, :] = torch.arange(64, dtype=torch.float32).view(1, 1, 64, 1)
        mgr.v_cache[:, 0, :, :64, :] = -mgr.k_cache[:, 0, :, :64, :]
        pc.insert_from_slot(mgr, 0, prompt, cached_end=64)
        self.assertEqual(pc.num_blocks, 4)

        # Duplicate prompt of length 64 must match only 48 tokens (3 blocks), leaving 16 uncached
        blocks, matched = pc.match(prompt)
        self.assertEqual(matched, 48)
        self.assertEqual(len(blocks), 3)

        # Restore into slot 1 and verify exact tensor copy + seq_lens update
        pc.restore_to_slot(mgr, 1, blocks)
        self.assertEqual(mgr.seq_lens[1], 48)
        self.assertTrue(
            torch.equal(mgr.k_cache[:, 1, :, :48, :], mgr.k_cache[:, 0, :, :48, :])
        )
        self.assertTrue(
            torch.equal(mgr.v_cache[:, 1, :, :48, :], mgr.v_cache[:, 0, :, :48, :])
        )

    def test_shared_prefix_non_aligned_divergence(self):
        mgr = FakeKVManager()
        pc = self._make_cache()

        # First 40 tokens identical, diverge at token 40 -> 2 full 16-token blocks (32 tokens)
        p1 = list(range(1, 65))
        p2 = list(range(1, 41)) + list(range(500, 524))

        mgr.k_cache[:, 0, :, :64, :] = 1.5
        pc.insert_from_slot(mgr, 0, p1, cached_end=64)

        blocks, matched = pc.match(p2)
        self.assertEqual(matched, 32)
        self.assertEqual(len(blocks), 2)

    def test_short_prompt_matches_zero_blocks(self):
        mgr = FakeKVManager()
        pc = self._make_cache()
        p_short = list(range(1, 17))  # 16 tokens; max_reusable = 15 < 16

        pc.insert_from_slot(mgr, 0, p_short, cached_end=16)
        blocks, matched = pc.match(p_short)
        self.assertEqual(matched, 0)
        self.assertEqual(blocks, [])

    def test_max_blocks_cap_is_respected(self):
        mgr = FakeKVManager()
        pc = self._make_cache(max_blocks=2)
        prompt = list(range(1, 65))  # 4 blocks, cap is 2

        pc.insert_from_slot(mgr, 0, prompt, cached_end=64)
        self.assertEqual(pc.num_blocks, 2)

        blocks, matched = pc.match(prompt)
        self.assertEqual(matched, 32)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Qwen exactness tests")
class TestPrefixCacheGPUExactness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.model import load_context
        cls.ctx = load_context()

    def _run_and_verify(self, requests):
        from collections import defaultdict
        from src.phase_b_and_c import make_simple
        from tests.oracle import oracle_generate

        engine = make_simple(self.ctx, "phase-c")
        collected = defaultdict(list)

        def emit(rid, tok):
            self.assertIs(type(tok), int)
            collected[rid].append(tok)

        pending = requests
        while pending or engine.has_work:
            engine.step(pending, emit)
            pending = []

        for req in requests:
            expected = oracle_generate(self.ctx, req["prompt_ids"], req["output_tokens"])
            self.assertEqual(
                collected[req["request_id"]],
                expected,
                f"Token mismatch on {req['request_id']}",
            )
        return engine.get_stats()

    def test_exact_duplicates_shared_prefix_short_and_budget_one(self):
        shared_200 = [17 + (i % 50) for i in range(200)]
        prompt_128 = [42 + (i % 30) for i in range(128)]
        prompt_512 = [100 + (i % 60) for i in range(512)]

        requests = [
            # 1. Exact duplicate 128-token prompts (2nd has output_tokens=1)
            dict(request_id="dup128_a", arrival_ms=0, prompt_ids=prompt_128, output_tokens=8),
            dict(request_id="dup128_b", arrival_ms=0, prompt_ids=list(prompt_128), output_tokens=1),
            # 2. Exact duplicate 512-token prompts (spans multiple 256-token chunks)
            dict(request_id="dup512_a", arrival_ms=0, prompt_ids=prompt_512, output_tokens=6),
            dict(request_id="dup512_b", arrival_ms=0, prompt_ids=list(prompt_512), output_tokens=6),
            # 3. Non-aligned 200-token shared prefix + divergent suffixes
            dict(request_id="near_a", arrival_ms=0, prompt_ids=shared_200 + [901] * 80, output_tokens=5),
            dict(request_id="near_b", arrival_ms=0, prompt_ids=shared_200 + [902] * 80, output_tokens=5),
            # 4. Short prompt (<= 16 tokens)
            dict(request_id="short_a", arrival_ms=0, prompt_ids=[17] * 12, output_tokens=4),
            dict(request_id="short_b", arrival_ms=0, prompt_ids=[17] * 12, output_tokens=1),
        ]

        stats = self._run_and_verify(requests)
        self.assertGreaterEqual(stats["prefix_hit_requests"], 3)
        self.assertGreaterEqual(stats["prefix_hit_tokens"], 112 + 496 + 192)

    def test_replay_isolation_starts_empty(self):
        from src.phase_b_and_c import make_simple
        e1 = make_simple(self.ctx, "phase-c")
        e2 = make_simple(self.ctx, "phase-c")
        self.assertEqual(e1.prefix_cache.num_blocks, 0)
        self.assertEqual(e2.prefix_cache.num_blocks, 0)
        self.assertIsNot(e1.prefix_cache, e2.prefix_cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)