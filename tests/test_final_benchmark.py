"""CPU-only tests of the final benchmark protocol and real archive."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from phase_final_benchmark import (REGISTRY,BRIDGES,TRIALS,PUBLIC,F12,D43,verified_manifest,schedule,summarize,parse_args)
from phase_e_tools import read_json
from src.execution.f12_policy import A

class FinalBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=verified_manifest()
        cls.saved=read_json(cls.manifest['evidence']['f12']['path'])
        cls.requests=read_json('public-inputs.json')

    def test_real_qualified_archive(self):
        self.assertEqual(set(self.manifest['public_oracle']),set(PUBLIC))
        self.assertTrue(self.manifest['f12_previous_gate']['qualified'])
        self.assertEqual(self.manifest['f12_plan']['expected_capture_count'],57)
        self.assertEqual(len(self.manifest['short_keys']),17)
        self.assertEqual(len(self.manifest['f9_selection']['verify_keys']),16)
        self.assertEqual(len(REGISTRY),17)
        self.assertEqual(len(BRIDGES),2)

    def test_exact_three_trials_per_arm(self):
        for mode in ('blocks','rounds'):
            jobs=schedule(REGISTRY,120027,mode)
            for v in REGISTRY:self.assertEqual(sorted(i for name,indices in jobs if v==name for i in indices),list(range(TRIALS)))
        # Each arm shifts to a different order position in all three rounds.
        jobs=schedule(REGISTRY,120027,'rounds');n=len(REGISTRY)
        for v in REGISTRY:self.assertEqual(len({[x[0] for x in jobs[i*n:(i+1)*n]].index(v) for i in range(3)}),3)

    def test_summary_fails_closed_on_partial_or_wrong_token(self):
        variants=['v0',D43,F12]
        rows={f:{v:[] for v in variants} for f in PUBLIC}
        # Test-only fixture built from actual archived raw trials; no synthetic
        # benchmark evidence is created or written.
        for f in PUBLIC:
            for i in range(3):
                for v in variants:
                    q=deepcopy(self.saved['rounds'][f][i]['arms'][A if v==F12 else D43])
                    q['trial']=i+1;q['metrics']['peak_reserved_mib']=q['gpu_telemetry']['peak_reserved_mib']
                    rows[f][v].append(q)
        refs=self.manifest['public_oracle']
        result=summarize(rows,variants,refs,self.requests)
        self.assertTrue(result['complete']);self.assertTrue(result['all_exact'])
        self.assertIsNone(result['table'][0]['p95_worst_gap_ms'])
        rows['burst'][F12][0]['result']['token_ids']['b0'][0]+=-1
        self.assertFalse(summarize(rows,variants,refs,self.requests)['all_exact'])
        rows['pressure'][F12].pop()
        self.assertFalse(summarize(rows,variants,refs,self.requests)['complete'])

    def test_cli_refuses_overwrite(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'out.json'
            self.assertEqual(parse_args(['--out',str(p)]).schedule,'blocks')
            with self.assertRaises(SystemExit):parse_args(['--out',str(p),'--variants','v0',F12])
            p.touch()
            with self.assertRaises(SystemExit):parse_args(['--out',str(p)])

if __name__=='__main__':unittest.main()
