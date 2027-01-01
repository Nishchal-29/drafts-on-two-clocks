"""Pure layout/gate tests and tiny-Qwen CPU tensor tests for F.4.2."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.execution.f42_policy import (layout, prefix_snapshot, summarize,
    ARMS, TIMING_CASES, PRIMARY, TIE_TARGETS)
from phase_f42_probe import select_audit
from phase_e_tools import sha256


class AuditSelectionTests(unittest.TestCase):
    def test_pinned_oracle_not_synthetic_adapter_fixture(self):
        with TemporaryDirectory() as tmp:
            project=Path(tmp)
            inputs=project/"public-inputs.json"
            oracle=project/"public-oracle.json"
            adapter=project/"adapter-canary.json"
            inputs.write_text("{}",encoding="utf-8")
            oracle.write_text('{"expected_token_ids":[11]}',encoding="utf-8")
            adapter.write_text('{"synthetic_logits":[]}',encoding="utf-8")
            results=project/"results"
            results.mkdir()
            audit=dict(complete=True,exact=True,decision="f42-prefill-only-packing",
                       inputs_sha256=sha256(inputs),canary_sha256=sha256(oracle))
            valid=results/"phase_f41_audit_001.json"
            valid.write_text(json.dumps(audit),encoding="utf-8")
            newer=results/"phase_f41_audit_002.json"
            newer.write_text(json.dumps(dict(audit,complete=False)),encoding="utf-8")
            self.assertEqual(select_audit(project),valid)
            with self.assertRaisesRegex(ValueError,"public-oracle fingerprint mismatch"):
                select_audit(project,canary=adapter)


class LayoutTests(unittest.TestCase):
    def test_trace_triple_positions_and_endpoints(self):
        segments,m,logits=layout([(1,112,16,128),(4,240,16,256),(6,496,16,512)],8,840)
        self.assertEqual(m,48)
        self.assertEqual(logits,(15,31,47))
        self.assertEqual([(s.start,s.end) for s in segments],[(0,16),(16,32),(32,48)])

    def test_mixed_and_empty_logits(self):
        self.assertEqual(layout([(0,0,128,128),(5,0,112,768)],8,840)[1:],(240,(127,)))
        self.assertEqual(layout([(0,0,128,512),(5,0,128,512)],8,840)[1:],(256,()))

    def test_reject_capacity_duplicates_and_invalid(self):
        for rows in ([(0,0,129,129),(1,0,128,128)],[(0,0,2,2),(0,0,2,2)],
                     [(0,3,2,4),(1,0,1,1)],[(0,0,1,840),(1,0,1,1)],
                     [(0,4,1,4),(1,0,1,1)],[(0,0,3,3)],[(0,0,0,4),(1,0,1,1)],
                     [(8,0,1,1),(1,0,1,1)]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                layout(rows,8,840)

    def test_prefix_snapshot_never_uses_future_publication(self):
        p={"a":[1]*32,"b":[1]*16+[2]*16}
        trace=[dict(step=1,first=dict(request_id="a",original_offset=0,prefix_hit=0,
                                      old_length=0,chunk=32))]
        self.assertEqual(prefix_snapshot(p,trace,1),{"a":0,"b":0})
        self.assertEqual(prefix_snapshot(p,trace,2),{"a":16,"b":16})


def qualified_report():
    ids=[*TIMING_CASES,"s0-staged-240","ties"]
    report=dict(pinned_canary_exact=True,discarded_warmup_complete=True,
                settings=dict(repeats=5,numerical_case_ids=ids),timing=[],numerical=[])
    for name in TIMING_CASES:
        row=dict(case_id=name,physical_rows=48,plan=dict(source="burst",segments=[
            dict(old_length=112,chunk=16),dict(old_length=240,chunk=16),dict(old_length=496,chunk=16)]),
            breakdown={k:dict(cuda_ms=5.,event_pairs=1) for k in
                       ("projections_mlp","segment_sdpa_kv","lm_head_gather")},
            arms={a:dict(wall_ms=[40. if a=="packed-prefill" else 101.]*5,
                         predictions=[[1,2,3]]*5,repeat_predictions_agree=True) for a in ARMS})
        report["timing"].append(row)
    targets=[dict(request_id=f"{seed}:{rid}",offset=off,expected=token,oracle_exact=True,
                  all_arms_exact=True,packed_exposed=True)
             for seed,ts in TIE_TARGETS.items() for rid,off,token in ts]
    for name in ids:
        row=dict(case_id=name,targets=targets if name=="ties" else [],
            arms={a:dict(exact=True,valid_prefix_unchanged=True,finite_kv=True,ownership_ok=True,
                         actual_packed_rounds=int(a=="packed-prefill"),first_tokens=[[1,2,3]]) for a in ARMS})
        if name in ("mixed-128-112","pressure-cold-256","s0-staged-240"):
            row["targets"]=[dict(request_id="s0",offset=15,expected=11,oracle_exact=True,
                                 all_arms_exact=True,packed_exposed=True)]
        if name=="pressure-cold-256":
            row["idle_start_separate_bonus"]=dict(exact=True,prefix_hits={"s0":0,"s1":16})
        report["numerical"].append(row)
    return report


class GateTests(unittest.TestCase):
    def test_positive_gate_only_authorizes_later_pilot(self):
        summary=summarize(qualified_report())
        self.assertTrue(summary["ready_for_scheduler_pilot"])
        self.assertFalse(summary["scheduler_authorized"])
        self.assertEqual(summary["mined_offsets_covered"],18)
        self.assertEqual(summary["triple_gain_ms"],61.)

    def test_nonpromotion_on_latency_drift_missing_or_unexposed(self):
        for key in ("slow","small-gain","drift","missing","unexposed","timed-parity","wrong-primary","missing-profile"):
            with self.subTest(key=key):
                r=qualified_report()
                if key=="slow":
                    r["timing"][0]["arms"]["packed-prefill"]["wall_ms"]=[51.]*5
                elif key=="small-gain":
                    r["timing"][0]["arms"]["separate-original"]["wall_ms"]=[94.]*5
                elif key=="drift":
                    r["numerical"][0]["arms"]["packed-prefill"]["exact"]=False
                elif key=="missing":
                    r["numerical"].pop()
                elif key=="unexposed":
                    r["numerical"][-1]["targets"][0]["packed_exposed"]=False
                elif key=="timed-parity":
                    r["timing"][0]["arms"]["packed-prefill"]["predictions"]=[[1,2,4]]*5
                elif key=="wrong-primary":
                    r["timing"][0]["plan"]["segments"][2]["old_length"]=128
                else:
                    r["timing"][0]["breakdown"].pop("segment_sdpa_kv")
                self.assertFalse(summarize(r)["ready_for_scheduler_pilot"])


try:
    import torch
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from src.phase_b_and_c import SimpleLeanExecutor
    from src.static_request import StaticRequestState
    from src.execution.packed_prefill_executor import PackedPrefillExecutor
    HAS_TORCH=True
except ModuleNotFoundError as exc:
    if exc.name not in ("torch","transformers"):
        raise
    HAS_TORCH=False


@unittest.skipUnless(HAS_TORCH,"Requires torch/transformers CPU runtime")
class ExecutorTests(unittest.TestCase):
    def setup_case(self):
        torch.manual_seed(42)
        config=Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,
            layer_types=["full_attention","full_attention"],attention_dropout=0.)
        config._attn_implementation="sdpa"
        model=Qwen2ForCausalLM(config).eval()
        ex=SimpleLeanExecutor(SimpleNamespace(target=model,device="cpu",max_active=8),
                               contiguous_fast_path=True)
        cache=ex.cache
        # Fill all storage with a recognizable value to test untouched slices.
        cache.k_cache.fill_(.125);cache.v_cache.fill_(-.25)
        slots=[cache.allocate() for _ in range(6)]
        reqs=[StaticRequestState("a",0.,list(range(1,9)),4,kv_slot_id=slots[1]),
              StaticRequestState("b",0.,list(range(11,24)),4,kv_slot_id=slots[3]),
              StaticRequestState("c",0.,list(range(31,41)),4,kv_slot_id=slots[5])]
        for r,old in zip(reqs,(3,7,0),strict=True):
            if old:
                assert ex.prefill_chunk(r,old) is None
        return ex,PackedPrefillExecutor(model,cache),reqs

    @unittest.skipUnless(HAS_TORCH,"Requires torch")
    def test_ragged_mixed_attention_and_kv_isolation(self):
        ex,packed,reqs=self.setup_case();c=ex.cache
        old=list(c.seq_lens)
        before=(c.k_cache.clone(),c.v_cache.clone())
        chunks=[5,2,10]  # A and C final; cached B intermediate
        expected=[ex.prefill_chunk(copy.copy(r),n) for r,n in zip(reqs,chunks,strict=True)]
        ref=(c.k_cache.clone(),c.v_cache.clone())
        for r in reqs:c.rollback(r.kv_slot_id,old[r.kv_slot_id])
        c.k_cache.copy_(before[0]);c.v_cache.copy_(before[1])
        with patch.object(packed,"_attention",wraps=packed._attention) as attention:
            result=packed.forward(reqs,chunks)
            self.assertEqual(attention.call_count,6)
        self.assertEqual(result.tokens,expected)
        self.assertEqual(result.final_segment_indices,(0,2))
        self.assertEqual(result.physical_rows,17)
        self.assertEqual([r.prefill_offset for r in reqs],[3,7,0])
        ends={r.kv_slot_id:old[r.kv_slot_id]+n for r,n in zip(reqs,chunks,strict=True)}
        for actual,snapshot,reference in zip((c.k_cache,c.v_cache),before,ref,strict=True):
            for s in range(c.max_active):
                start,end=old[s],ends.get(s,old[s])
                self.assertTrue(torch.equal(actual[:,s,:,:start,:],snapshot[:,s,:,:start,:]))
                self.assertTrue(torch.equal(actual[:,s,:,end:,:],snapshot[:,s,:,end:,:]))
                torch.testing.assert_close(actual[:,s,:,start:end,:],reference[:,s,:,start:end,:],
                                           atol=1e-5,rtol=1e-4)
        self.assertEqual(c.seq_lens,[ends.get(s,n) for s,n in enumerate(old)])
        self.assertFalse(c.in_forward)

    def test_all_intermediate_skips_head(self):
        ex,packed,reqs=self.setup_case()
        with patch.object(ex.model.lm_head,"forward",side_effect=AssertionError("LM head called")):
            result=packed.forward(reqs,[2,2,3])
        self.assertEqual(result.tokens,[None,None,None])
        self.assertEqual(result.device_ids.numel(),0)

    def test_failure_is_transactional_and_retry_valid(self):
        ex,packed,reqs=self.setup_case();c=ex.cache
        old=list(c.seq_lens)
        before=(c.k_cache.clone(),c.v_cache.clone())
        attention=packed._attention
        count=0
        def fail(*a,**kw):
            nonlocal count
            count+=1
            if count==4:
                raise RuntimeError("injected failure")
            return attention(*a,**kw)
        with patch.object(packed,"_attention",side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,"injected"):
                packed.forward(reqs,[5,2,10])
        self.assertEqual(c.seq_lens,old)
        self.assertFalse(c.in_forward)
        for actual,snapshot in zip((c.k_cache,c.v_cache),before,strict=True):
            for s,n in enumerate(old):
                self.assertTrue(torch.equal(actual[:,s,:,:n,:],snapshot[:,s,:,:n,:]))
        out=packed.forward(reqs,[5,2,10])
        self.assertIsNotNone(out.tokens[0])

    def test_reject_decode_rows_and_invalid_ownership(self):
        ex,packed,reqs=self.setup_case();c=ex.cache
        self.assertRaises(ValueError,packed.forward,[reqs[0],reqs[0]],[1,1])
        reqs[0].emitted_count=1
        self.assertRaises(ValueError,packed.forward,reqs,[1,1,1])
        reqs[0].emitted_count=0
        c.release(reqs[0].kv_slot_id)
        self.assertRaises(ValueError,packed.forward,reqs,[1,1,1])


if __name__=="__main__":
    unittest.main()
