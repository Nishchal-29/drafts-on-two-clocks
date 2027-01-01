"""CPU-only F.3R.7 contracts; real FP16 validation is the pinned T4 run."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from phase_f3r_recovery_qualify import RecoveryProbe, variant
from src.execution.f3r_recovery_qualify_plan import (BASE, POLICIES, tail_dispatch,
    target_groups, policy_arm_ok, select_recovery, stress_coverage, full_gate)
from src.execution.f3r_qualify_plan import margin_audit, calibrate
from tests.test_f3r_qualify import aa_cases


class Tensor:
    def __init__(self,values):self.values=list(values);self.shape=(1,len(self.values))
    def __getitem__(self,index):
        if isinstance(index,tuple) and len(index)==2:return Tensor(self.values[index[1]])
        return self
    def argmax(self,**kw):return self
    def flatten(self):return self
    def tolist(self):return self.values
    def item(self):return self.values[0]


class TestSerialOptimizations(unittest.TestCase):
    def probe(self):
        p=RecoveryProbe.__new__(RecoveryProbe);p.repair_policy='serial-opt'
        p.tensor=lambda xs:Tensor(xs);p.torch=SimpleNamespace(cat=lambda xs,dim:Tensor([v for x in xs for v in x.values]))
        p.stats=dict(deferred_history_rows=0,skipped_prefill_heads=0,skipped_prefill_logit_rows=0)
        p.selective=SimpleNamespace(_serial_forward=MagicMock(side_effect=lambda ids,cache,kind:
            SimpleNamespace(past_key_values=cache,logits=Tensor([ids.item()+1]))))
        return p

    def test_deferred_matches_committed_history_and_q1_shapes(self):
        p=self.probe();r=SimpleNamespace(request_id='r',output_ids=[10,11,12,13]);cache=object()
        c,t,n=p.catchup_reference(r,cache,Tensor([10]),1)
        self.assertIs(c,cache);self.assertEqual((t.item(),n),(13,4))
        self.assertEqual([x.args[0].values for x in p.selective._serial_forward.call_args_list],[[10],[11],[12]])
        self.assertEqual(p.stats['deferred_history_rows'],4)
        p.selective._serial_forward.reset_mock()
        self.assertEqual(p.catchup_reference(r,cache,Tensor([12]),3)[2],4)
        self.assertEqual([x.args[0].values for x in p.selective._serial_forward.call_args_list],[[12]])

    def test_deferred_rejects_prior_committed_disagreement(self):
        p=self.probe();r=SimpleNamespace(request_id='r',output_ids=[10,99,100])
        with self.assertRaisesRegex(RuntimeError,'previously committed token at position 1'):
            p.catchup_reference(r,object(),Tensor([10]),1)
        self.assertEqual(p.stats['deferred_history_rows'],0)

    def test_headless_only_nonfinal_chunks(self):
        p=self.probe();cache=object()
        from contextlib import nullcontext
        base=MagicMock(return_value=SimpleNamespace(past_key_values=cache))
        p.selective.model=SimpleNamespace(model=base);p.selective.fusion=SimpleNamespace(unfused=nullcontext)
        p.selective._serial_forward=MagicMock(return_value=SimpleNamespace(past_key_values=cache,logits=Tensor([17])))
        r=SimpleNamespace(prompt_ids=list(range(257)))
        c,t,n=p.build_reference(r)
        self.assertIs(c,cache);self.assertEqual((t.item(),n),(17,1))
        self.assertEqual([x.kwargs['input_ids'].shape[1] for x in base.call_args_list],[128,128])
        self.assertEqual(p.selective._serial_forward.call_args.args[0].values,[256])
        self.assertEqual(p.stats['skipped_prefill_heads'],2)
        self.assertEqual(p.stats['skipped_prefill_logit_rows'],256)
        base.reset_mock();p.build_reference(SimpleNamespace(prompt_ids=list(range(128))))
        base.assert_not_called()
        self.assertEqual(p.selective._serial_forward.call_args.args[0].shape,(1,128))


def arm(ms=100.,guard=0.,policy='serial',repaired=False,hybrid=True):
    events=[];signatures=[]
    if repaired:
        event=dict(request_id='r',offset=4)
        if policy=='serial-opt':event['canonical_audit']=dict(prefix_exact=True,prediction_exact=True,kv_bitwise=True,finite=True)
        if policy.startswith('block-'):event['block']=dict(accepted=True,serial_audit=dict(prefix_exact=True,prediction_exact=True,finite=True))
        events.append(event);signatures.append(['r',4,'q1',11,11,policy.startswith('block-'),None])
    stats=dict(repairs=int(repaired),repair_signatures=signatures,block_accepts=int(repaired and policy.startswith('block-')),
               deferred_history_rows=4 if repaired and policy=='serial-opt' else 0,skipped_prefill_heads=0)
    return dict(exact=True,trials_exact=True,finite=True,invariants=True,unresolved=[],alignment_ok=True,
        events=events,stats=stats,trials=[dict(stats=dict(stats)) for _ in range(3)],
        timing=dict(samples=[dict(full_ms=ms,prompt_ms=ms,worst_gap_ms=ms)]*3,median_guard_work_ms=guard),
        margin_audit=margin_audit([]),hybrid_steps=int(hybrid),steps=[],outputs={'r':[11]},max_consecutive=0)


class TestEvidence(unittest.TestCase):
    def test_positive_guard_and_tail_boundaries(self):
        self.assertEqual(variant('serial-opt')['threshold'],.015625)
        self.assertEqual(variant('block-all')['block'],'all')
        self.assertTrue(variant('block-strict')['block_strict'])
        self.assertEqual(tail_dispatch(7,1,256,256,16).mode,'separate')
        self.assertEqual(tail_dispatch(7,16,256,256,16).mode,'hybrid')
        self.assertEqual(tail_dispatch(7,384,128,256,16).chunk,240)
        self.assertEqual(tail_dispatch(0,1,0,256,16).mode,'prefill')

    def test_every_optimized_repair_requires_bitwise_audit(self):
        a=arm(policy='serial-opt',repaired=True)
        self.assertTrue(policy_arm_ok(a,'serial-opt'))
        a['events'][0]['canonical_audit']['kv_bitwise']=False
        self.assertFalse(policy_arm_ok(a,'serial-opt'))
        a['events'][0]['canonical_audit']['kv_bitwise']=True
        a['trials'][0]['stats']['repair_signatures']=[['different']]
        self.assertFalse(policy_arm_ok(a,'serial-opt'))

    def test_block_audit_and_selection(self):
        c=dict(case_id='r',arms={BASE:arm(300,200,repaired=True),
            'adaptive-serial-opt':arm(270,170,'serial-opt',True),
            'adaptive-block-all':arm(150,50,'block-all',True),
            'adaptive-block-strict':arm(280,180,'block-strict',True)})
        self.assertEqual(select_recovery([c],['r'])['selected'],'block-all')
        c['arms']['adaptive-block-all']['events'][0]['block']['serial_audit']['prediction_exact']=False
        self.assertEqual(select_recovery([c],['r'])['selected'],'serial-opt')
        c['arms']['adaptive-serial-opt']['stats']['deferred_history_rows']=0
        c['arms']['adaptive-block-strict']['events'][0]['block']['serial_audit']['finite']=False
        self.assertEqual(select_recovery([c],['r'])['selected'],'serial')

    def test_target_groups_counts_and_no_duplicates(self):
        cases=[];paired=[]
        for i in range(98):
            cases.append(dict(case_id=str(i),arms={BASE:arm(repaired=i<10)}))
            paired.append(dict(case_id=str(i),hybrid=i<15,violations=['x'] if i<22 else [],fallback_equivalent=True))
        prior=dict(cases=cases,summary=dict(paired_cases=paired),historical=[dict(case_id='h0'),dict(case_id='h1')],
                   stress_cases=[dict(case_id=f's{i}') for i in range(17)])
        groups=target_groups(prior)
        self.assertEqual(sum(map(len,groups.values())),41)
        prior['stress_cases'].pop()
        with self.assertRaises(ValueError):target_groups(prior)

    def test_forced_exposure_cannot_be_replaced_by_tail_fallback(self):
        a=arm();a['margin_audit']['exposed_mined_keys']=[['r',0]]
        c=dict(case_id='s',seed=42,request_id='r',arms={BASE:a})
        m=[dict(seed=42,plans=[dict(case_id='s')],targets=[dict(request_id='r',offset=0)])]
        self.assertTrue(stress_coverage([c],m,BASE)['passed'])
        a['hybrid_steps']=0
        self.assertFalse(stress_coverage([c],m,BASE)['passed'])

    def test_full_gate_does_not_authorize_incomplete_or_slow(self):
        cases=[]
        for i in range(98):
            is_hybrid=i!=0;b=i%7+1
            a=arm(70 if is_hybrid else 100,hybrid=is_hybrid)
            if is_hybrid:a['steps']=[dict(mode='hybrid',batch=b)];a['max_consecutive']=8
            cases.append(dict(case_id=str(i),complete=True,context='consecutive-64',batch=b,donor_id='d',
                arms={'candidate':a,'separate-raw':arm(hybrid=False),'separate-positive':arm(hybrid=False)}))
        ids=[c['case_id'] for c in cases];cal=calibrate(aa_cases())
        self.assertTrue(full_gate(cases,ids,'serial',cal)['ready_for_scheduler_pilot'])
        self.assertFalse(full_gate(cases[:-1],ids,'serial',cal)['ready_for_scheduler_pilot'])
        cases[1]['arms']['candidate']['timing']['samples'][0]['worst_gap_ms']=300
        cases[1]['arms']['candidate']['timing']['samples'][1]['worst_gap_ms']=300
        self.assertFalse(full_gate(cases,ids,'serial',cal)['ready_for_scheduler_pilot'])


if __name__=='__main__':unittest.main()
