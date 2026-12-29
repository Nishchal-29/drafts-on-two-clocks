import json
import unittest
import torch
import transformers

from src.model import load_context, TARGET_REVISION
from src.baseline import BaselineEngine
from src.phase_b_and_c import make_simple
from tests.oracle import oracle_generate

@unittest.skipUnless(torch.cuda.is_available(), "Colab T4 GPU required")
class TestOfficialQwenCanary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("public-oracle.json") as f:
            cls.canary = json.load(f)
        cls.ctx = load_context()

    def test_environment_matches_judge(self):
        c = self.canary
        self.assertEqual(torch.cuda.get_device_name(0), c["gpu"])
        self.assertEqual(str(torch.__version__), c["torch"])
        self.assertEqual(transformers.__version__, c["transformers"])
        self.assertEqual(TARGET_REVISION, c["revision"])
        self.assertEqual(str(next(self.ctx.target.parameters()).dtype), f"torch.{c['dtype']}")

    def test_local_oracle_matches_official_canary(self):
        req = self.canary["request"]
        actual = oracle_generate(self.ctx, req["prompt_ids"], req["output_tokens"])
        self.assertEqual(actual, self.canary["expected_token_ids"])

    def _run_engine(self, engine, arrivals):
        out = {}
        def emit(rid, tok):
            self.assertIs(type(tok), int)
            out.setdefault(rid, []).append(tok)

        pending = arrivals
        while pending or engine.has_work:
            engine.step(pending, emit)
            pending = []
        return out

    def test_engines_match_canary_solo_and_batched(self):
        req = self.canary["request"]
        expected = self.canary["expected_token_ids"]

        # 1. Solo check across baseline + optimized variants
        for name, factory in [
            ("baseline", BaselineEngine),
            ("bplus-graph", lambda ctx: make_simple(ctx, "bplus-graph")),
            ("phase-c-graph", lambda ctx: make_simple(ctx, "phase-c-graph")),
        ]:
            out = self._run_engine(factory(self.ctx), [req])
            self.assertEqual(out[req["request_id"]], expected, f"Solo mismatch on {name}")

        # 2. Ragged-batch check: run canary alongside a 512-token request in phase-c-graph
        companion = {
            "request_id": "long_companion",
            "arrival_ms": 0,
            "prompt_ids": [42] * 512,
            "output_tokens": 8,
        }
        out = self._run_engine(make_simple(self.ctx, "phase-c-graph"), [req, companion])
        self.assertEqual(out[req["request_id"]], expected, "Ragged-batch mismatch on phase-c-graph")


if __name__ == "__main__":
    unittest.main(verbosity=2)