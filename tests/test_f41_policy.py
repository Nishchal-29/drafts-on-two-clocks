"""Pure CPU policy and optional tensor-backed scheduler tests."""
import unittest
from types import SimpleNamespace

from src.execution.f41_policy import (AUDIT, IDLE, BUDGET, CHUNKS, contexts_for,
    TIE_TARGETS, peek_prefix, plan_chunk, estimated_prefill_ms, decide_second,
    summarize_opportunities, frequent, calibrate, branch_decision)


def curve():
    return dict(prefill=[dict(chunk=q,context=k,final=f,wall_p95_ms=35.)
                         for q in CHUNKS for k in contexts_for(q) for f in (False,True)],
                q1_reserve_ms=31.,prefix_reserve_ms=2.)


def plan(rid, chunk, old=0, final=True):
    return dict(request_id=rid,chunk=chunk,old_length=old,final=final)


def decision(**updates):
    args=dict(variant=BUDGET,active_at_start=1,first=plan("a",128),second=plan("b",128),
              step_budget=256,active_now=1,speculative=False,recheck=False,
              oldest_age_ms=10.,curve=curve(),gap_budget_ms=90.)
    args.update(updates)
    return decide_second(**args)


class PolicyTests(unittest.TestCase):
    def test_peek_is_readonly_and_leaves_one_token(self):
        p=list(range(32))
        cache=SimpleNamespace(block_size=16,children={(-1,tuple(p[:16])):0,
                                                    (0,tuple(p[16:])):1})
        before=dict(cache.children)
        self.assertEqual(peek_prefix(cache,p),16)
        self.assertEqual(peek_prefix(cache,p+[99]),32)
        r=SimpleNamespace(prompt_ids=p+[99],prefill_offset=0,request_id="b")
        self.assertEqual(plan_chunk(r,256,cache)["chunk"],1)
        r.prefill_offset=5
        self.assertEqual(plan_chunk(r,256,cache)["old_length"],5)
        self.assertEqual(cache.children,before)

    def test_token_budget_and_no_fifo_bypass(self):
        self.assertEqual(decision()[0],"allow")
        self.assertEqual(decision(second=plan("b",129))[0],"token_budget")
        self.assertEqual(decision(second=plan("a",1))[0],"first_unfinished")
        self.assertEqual(decision(second=None)[0],"no_second")
        self.assertEqual(decision(variant=IDLE)[0],"idle_only")
        self.assertEqual(decision(speculative=True)[0],"speculative_or_recheck")
        self.assertEqual(decision(recheck=True)[0],"speculative_or_recheck")

    def test_deadline_reserves_next_decode_and_prefix_copy(self):
        self.assertEqual(decision(),("allow",83.))
        self.assertEqual(decision(oldest_age_ms=20.)[0],"decode_deadline")
        self.assertEqual(decision(oldest_age_ms=None)[0],"unknown_emit_age")
        self.assertEqual(decision(active_now=0,oldest_age_ms=None)[0],"allow")
        self.assertEqual(decision(second=plan("b",257),step_budget=512)[0],"unprofiled_shape")
        c=curve();c["prefix_reserve_ms"]=None
        self.assertEqual(decision(curve=c)[0],"unprofiled_shape")

    def test_curve_bucket_and_out_of_envelope(self):
        c=curve()
        self.assertEqual(estimated_prefill_ms(c,plan("a",65)),35.)
        self.assertIsNone(estimated_prefill_ms(c,plan("a",129,old=700)))
        c["prefill"].pop(0)
        self.assertIsNone(estimated_prefill_ms(c,plan("a",16,final=False)))

    def test_opportunity_counts_and_branching(self):
        rows=[dict(active_at_start=1,second_before={},shape_fits=i<3,
                   fresh_prefix_fit=i==1,decision="allow" if i==0 else "decode_deadline")
              for i in range(10)]
        a=summarize_opportunities(rows)["active"]
        self.assertEqual((a["shape_fits"],a["fresh_prefix_fits"],a["deadline_feasible"]),(3,1,1))
        self.assertTrue(frequent(a))
        self.assertEqual(branch_decision(a),"f42-prefill-only-packing")
        self.assertEqual(branch_decision(a,promoted=True),"qualify-f42-on-f41")
        self.assertEqual(branch_decision({"shape_fits":2,"fit_fraction":.5}),"f43-adaptive-budget")
        self.assertEqual(sum(map(len,TIE_TARGETS.values())),18)

    def test_aa_locked_band_and_no_noisy_promotion(self):
        def record(ms, family):
            return dict(exact=True,metrics=dict(p95_ttft_ms=ms,makespan_ms=ms*2,
                            p95_worst_gap_ms=ms if family=="pressure" else None))
        pairs={w:[dict(a=record(100,w),b=record(101,w)) for _ in range(5)]
               for w in ("burst","pressure")}
        self.assertTrue(calibrate(pairs,5)["passed"])
        for row in pairs["pressure"]:
            row["b"]=record(120,"pressure")
        self.assertFalse(calibrate(pairs,5)["passed"])

    def test_performance_screen_requires_real_packing_and_both_clocks(self):
        from phase_f41_tools import screen
        from src.execution.phase_f_config import FROZEN
        def record(ttft,gap,extra=0):
            return dict(exact=True,metrics=dict(p95_ttft_ms=ttft,p95_worst_gap_ms=gap,
                        makespan_ms=200.,peak_allocated_mib=1000.),
                        stats=dict(f41_extra_segments=extra,f41_active_extra_segments=extra))
        cal={"passed":True,"metrics":{f"{w}:{k}":{"locked_ratio":0.}
             for w in ("burst","pressure") for k in ("p95_ttft_ms","p95_worst_gap_ms","makespan_ms")}}
        report=dict(expected_trials={"burst":3,"pressure":3},calibration=cal,
            workloads={"burst":{FROZEN:[record(100,None)]*3,BUDGET:[record(94,None,1)]*3},
                       "pressure":{FROZEN:[record(100,90)]*3,BUDGET:[record(100,92,1)]*3}})
        a={"shape_fits":4,"fit_fraction":.2}
        self.assertTrue(screen(report,BUDGET,a)["eligible"])
        report["workloads"]["pressure"][BUDGET]=[record(100,96,1)]*3
        self.assertFalse(screen(report,BUDGET,a)["eligible"])
        report["workloads"]["pressure"][BUDGET]=[record(100,92,1)]*3
        report["workloads"]["burst"][BUDGET]=[record(94,None)]*3
        self.assertFalse(screen(report,BUDGET,a)["eligible"])


try:
    import torch
    from tests.test_phase_d import SyntheticExecutor
    from src.phase_f41 import PhaseF41Engine
    HAS_TORCH=True
except ModuleNotFoundError as exc:
    if exc.name not in ("torch","transformers"):
        raise
    HAS_TORCH=False


@unittest.skipUnless(HAS_TORCH,"Requires torch/transformers CPU runtime")
class SchedulerTests(unittest.TestCase):
    def engine(self, variant, deadline=1000.):
        return PhaseF41Engine(SimpleNamespace(max_active=8),variant,curve=curve(),
                              gap_budget_ms=deadline,_executor=SyntheticExecutor())

    def request(self,rid,prompt,budget):
        return dict(request_id=rid,arrival_ms=0,prompt_ids=prompt,output_tokens=budget)

    def test_publish_then_plan_recipient_and_release(self):
        p=list(range(1,33))*4
        e=self.engine(BUDGET)
        out=[]
        emit=lambda rid,t:out.append((rid,t))
        e.step([self.request("steady",[55]*32,5)],emit)
        e.step([self.request("donor",p,1),self.request("reader",p+[40]*17,4)],emit)
        row=e.prefill_rows[-1]
        self.assertTrue(row["executed_second"])
        self.assertTrue(row["fresh_prefix_fit"])
        self.assertEqual(row["second"]["chunk"],17)
        self.assertEqual(row["second"]["prefix_hit"],128)
        self.assertNotIn("donor",e.active)
        self.assertTrue(e.active["reader"].prefill_done)
        self.assertEqual(e.cache.get_seq_length(e.active["reader"].kv_slot_id),145)
        self.assertEqual(e.prefix_cache.lookup_calls,3)
        for _ in range(12):
            if not e.has_work: break
            e.step([],emit)
        self.assertFalse(e.has_work)
        self.assertFalse(e.cache.owned_slots)
        self.assertEqual(sum(rid=="reader" for rid,_ in out),4)

    def test_audit_does_not_restore_second_or_change_dispatch(self):
        e=self.engine(AUDIT)
        p=[3]*128
        e.step([self.request("a",p,1),self.request("b",p+[4],2)],lambda *_:None)
        self.assertEqual(e.executor.prefill_calls,1)
        self.assertEqual(e.prefix_cache.lookup_calls,1)
        self.assertEqual(e.active["b"].prefill_offset,0)
        self.assertEqual(e.cache.get_seq_length(e.active["b"].kv_slot_id),0)
        self.assertFalse(e.prefill_rows[-1]["executed_second"])

    def test_deadline_never_restore_rejected_candidate(self):
        e=self.engine(BUDGET,deadline=1.)
        e.step([self.request("steady",[55]*32,5)],lambda *_:None)
        p=[3]*128
        e.step([self.request("a",p,1),self.request("b",p+[4],2)],lambda *_:None)
        self.assertEqual(e.prefill_rows[-1]["decision"],"decode_deadline")
        self.assertEqual(e.active["b"].prefill_offset,0)
        self.assertEqual(e.cache.get_seq_length(e.active["b"].kv_slot_id),0)

    def test_idle_transition_preserves_natural_chunk(self):
        e=self.engine(IDLE)
        e.step([self.request("a",[3]*32,4),self.request("b",[4]*400,2)],lambda *_:None)
        row=e.prefill_rows[-1]
        self.assertTrue(row["executed_second"])
        self.assertEqual(row["budget"],512)
        self.assertEqual(row["second"]["chunk"],256) # new live stream => baseline active cap
        self.assertEqual(e.active["b"].prefill_offset,256)


if __name__=="__main__":
    unittest.main()
