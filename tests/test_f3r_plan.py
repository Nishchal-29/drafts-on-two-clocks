import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock
import json
from src.execution.f3r_plan import POLICIES, needs_repair, threshold, shape_grid, empirical_cost, gate


class TestF3R(unittest.TestCase):
    def test_taint_and_tight_threshold(self):
        self.assertFalse(needs_repair(False,0.,.125))
        self.assertFalse(needs_repair(True,0.,None))
        self.assertTrue(needs_repair(True,.0625,.0625))
        self.assertFalse(needs_repair(True,.09375,.0625))
        self.assertTrue(needs_repair(True,float('nan'),.0625))
        self.assertEqual(threshold('stage-a-downstream-125'),.125)

    def test_empirical_uses_rows_and_mixed_steps(self):
        x=empirical_cost(dict(checked_rows=200,repairs=2,repair_ms=60.,checked_batches=50,mixed_steps=20,stage_a_ms=10.),.2)
        self.assertEqual(x['repair_rate'],.01)
        self.assertEqual(x['mean_repair_ms'],30.)
        self.assertEqual(x['overhead_per_mixed_ms'],4.)
        self.assertIsNone(empirical_cost({},0.)['overhead_per_mixed_ms'])

    def test_gate(self):
        shapes=shape_grid();self.assertEqual(len(shapes),56)
        records={p:dict(exact=True,control_exact=True,finite=True,invariants=True,unresolved=[],shapes=shapes,max_consecutive=2) for p in POLICIES}
        report=dict(complete=True,canary_exact=True,case_ids=['a'],cases=[dict(case_id='a',complete=True,policies=records)],
                    shape_rows=[dict(shape=s,paired_gain_ms=25.,agrees=True,matched_states=True) for s in shapes],
                    empirical={p:dict(overhead_per_mixed_ms=5.) for p in POLICIES})
        self.assertTrue(gate(report)['proceed_to_scheduler'])
        records['raw']['control_exact']=False
        self.assertFalse(gate(report)['policies']['raw']['exact'])
        for p in POLICIES: report['empirical'][p]['overhead_per_mixed_ms']=11.
        self.assertFalse(gate(report)['proceed_to_scheduler'])
        report['shape_rows'].pop()
        self.assertFalse(gate(report)['complete'])

    def test_no_authorization_for_uncovered_shape(self):
        shapes=shape_grid()
        r=dict(exact=True,control_exact=True,finite=True,invariants=True,unresolved=[],shapes=[shapes[0]],max_consecutive=2)
        report=dict(complete=True,canary_exact=True,case_ids=['a'],cases=[dict(case_id='a',complete=True,policies={p:r for p in POLICIES})],
                    shape_rows=[dict(shape=s,paired_gain_ms=25.,agrees=True,matched_states=True) for s in shapes],
                    empirical={p:dict(overhead_per_mixed_ms=0.) for p in POLICIES})
        self.assertEqual(len(gate(report)['policies']['raw']['eligible']),1)
        r['unresolved']=['committed history differs']
        self.assertFalse(gate(report)['proceed_to_scheduler'])

    def test_downstream_guard_repairs_only_tainted_tight_rows_before_commit(self):
        from phase_f3r import Probe, totals
        p=Probe.__new__(Probe)
        reqs=[SimpleNamespace(hybrid_tainted=True,partition_tainted=False),
              SimpleNamespace(hybrid_tainted=False,partition_tainted=False),
              SimpleNamespace(hybrid_tainted=False,partition_tainted=True),
              SimpleNamespace(hybrid_tainted=True,partition_tainted=False)]
        p.graph=Mock();p.graph.decode_batch.return_value=([10,20,30,40],[.0625,.015625,.03125,.25])
        calls=[]
        p.repair=lambda r,t,*args: (calls.append(('repair',t)) or t+1)
        p.commit=lambda r,t:calls.append(('commit',t))
        stats=totals();p.decode(reqs,'downstream-0625',stats,[])
        self.assertEqual(calls,[('repair',10),('commit',11),('commit',20),('repair',30),('commit',31),('commit',40)])
        self.assertEqual(stats['checked_rows'],3)
        self.assertEqual(stats['checked_batches'],1)
        self.assertEqual(stats['hybrid_checked_rows'],2)
        self.assertEqual(stats['partition_checked_rows'],1)

    def test_full_validation_plans_cover_grid_and_original_failures(self):
        from phase_f3r import validation_plans
        inputs=json.loads((Path(__file__).resolve().parents[1]/'public-inputs.json').read_text())
        rows=[r for group in inputs.values() for r in group]
        p=SimpleNamespace(rows=rows)
        plans=validation_plans(p,inputs)
        self.assertEqual(len(plans),58)
        self.assertEqual({(r['batch'],r['chunk'],r['final']) for r in plans},set(shape_grid()))
        self.assertEqual([r['case_id'] for r in plans[-2:]],['drift-05','drift-12'])
        by_id={r['request_id']:r for r in rows}
        for r in plans[:-2]:
            remaining=len(by_id[r['request_id']]['prompt_ids'])-r['old_length']
            self.assertTrue(remaining==r['chunk'] if r['final'] else remaining>=2*r['chunk'])


if __name__=='__main__': unittest.main()
