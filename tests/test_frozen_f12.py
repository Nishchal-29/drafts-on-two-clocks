"""CPU-only release tests: no model downloads and no torch required."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from src.execution.f12_frozen_config import PLAN, COSTS, OPTIMIZED, ABLATION
from src.execution.f12_runtime import RuntimeOwner
from benchmark.milestones import REGISTRY, VARIANTS, load_config
from benchmark.public_submission import check_stats, timing_review

ROOT=Path(__file__).resolve().parents[1]


class DummyBank:
    def __init__(self,model,cache,plan,compact):
        self.cache=cache;self.plan=plan;self.graphs={'folded':object()};self.closed=False
        self.short=object();self.decode=NS(q1={256:object()},groups={(4,1):object()},verify={(1,5,148,'slot-0'):object()})
    def view(self,variant):return self.short,self.decode
    def inventory(self):return dict(prefill=24,verify=30,folded=3,graph_count=57,legacy_q1=0,legacy_groups=0)
    def close(self):self.closed=True


def dummy_owner():
    model=NS(parameters=lambda:iter([NS(dtype='fp16')]))
    ctx=NS(target=model,device='cuda',max_active=8)
    cache=NS(in_forward=False,owned_slots=set(),seq_lens=[0]*8)
    decoder=object();get=Mock(return_value=(cache,decoder));clear=Mock()
    def make(context,variant,runtime,costs):
        short,bank=runtime.view(variant)
        return NS(cache=cache,active={},waiting=[],has_work=False,prefix_cache=NS(num_blocks=0,children={}),
                  proposer=NS(local={},corpus={}),variant=variant,short=short,bank=bank,step=Mock(),get_stats=lambda:{})
    owner=RuntimeOwner(ctx,('mock',),components=(get,clear,DummyBank,make))
    return owner,ctx,get,clear


class FrozenPlanTests(unittest.TestCase):
    def test_config_exact_and_immutable(self):
        c=load_config();p=c['f12_plan']
        def plain(v):
            if hasattr(v,'items'):return {k:plain(x) for k,x in v.items()}
            if isinstance(v,tuple):return [plain(x) for x in v]
            return v
        for k,v in PLAN.items():self.assertEqual(plain(v),p[k])
        self.assertEqual(dict(COSTS),c['costs_ms'])
        self.assertEqual((len(PLAN['prefills']),len(PLAN['verify']),len(PLAN['folded_graphs'])),(24,30,3))
        with self.assertRaises(TypeError):PLAN['folded']['q1:256']='wrong'
        self.assertEqual(len(VARIANTS),17);self.assertEqual(set(VARIANTS),set(REGISTRY))
        self.assertNotIn(ABLATION,REGISTRY)

    def test_reuse_and_eager_view(self):
        o,c,_,clear=dummy_owner();bank=o.bank
        warm=o.fresh(c,OPTIMIZED);self.assertTrue(warm.bank.verify)
        timed=o.fresh(c,OPTIMIZED);self.assertIsNot(warm,timed);self.assertIs(o.bank,bank)
        with self.assertRaisesRegex(RuntimeError,'Stale'):warm.step([],lambda *_:None)
        eager=o.fresh(c,ABLATION);self.assertFalse(eager.bank.verify)
        self.assertTrue(bank.decode.verify);self.assertIs(eager.bank.q1,bank.decode.q1)
        self.assertEqual(eager.release_variant,ABLATION)
        o.close();clear.assert_called_once();self.assertTrue(bank.closed);self.assertIsNone(o.cache)
        with self.assertRaises(RuntimeError):eager.step([],lambda *_:None)

    def test_unfinished_replay_rejected(self):
        o,c,_,_=dummy_owner();o.fresh(c,OPTIMIZED);o.current.has_work=True
        with self.assertRaisesRegex(RuntimeError,'unfinished'):o.fresh(c,ABLATION)
        with self.assertRaisesRegex(RuntimeError,'unfinished'):o.close()
        self.assertFalse(o.bank.closed)

    def test_cache_identity_change_poisoned(self):
        o,c,get,_=dummy_owner();get.return_value=(object(),object())
        with self.assertRaisesRegex(RuntimeError,'storage'):o.fresh(c,OPTIMIZED)
        with self.assertRaisesRegex(RuntimeError,'poisoned'):o.fresh(c,ABLATION)

    def test_failed_step_poisoned(self):
        o,c,_,_=dummy_owner();e=o.fresh(c,OPTIMIZED);o.current.step.side_effect=ValueError('synthetic failure')
        with self.assertRaises(ValueError):e.step([],lambda *_:None)
        with self.assertRaisesRegex(RuntimeError,'poisoned'):o.fresh(c,OPTIMIZED)

    def test_archived_stats_match_release_counters(self):
        ref=json.loads((ROOT/'benchmark/release_reference.json').read_text())
        f=ROOT/'results'/ref['final_public']['file']; old=json.loads(f.read_text())
        for family in ('burst','pressure'):
            r=old['workloads'][family][OPTIMIZED][0];s=r['stats'].copy()
            s.update(release_variant=OPTIMIZED,release_inventory=DummyBank(None,None,{},True).inventory())
            check_stats(s,'optimized',ref['cases'][family]['requests'],ref['cases'][family],known_coverage=True)
            s['release_variant']=ABLATION
            with self.assertRaisesRegex(ValueError,'Ablation used'):check_stats(s,'ablation',ref['cases'][family]['requests'],known_coverage=True)
        rows=[{**r,'variant':'optimized'} for r in ref['public_metrics'] if r['variant']==OPTIMIZED]
        self.assertTrue(timing_review(rows,ref)['passed'])
        rows[1]['p95_worst_gap_ms']=1000
        self.assertFalse(timing_review(rows,ref)['passed'])

if __name__=='__main__':unittest.main()
