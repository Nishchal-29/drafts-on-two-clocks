"""Active milestone registry and saved benchmark checks; old protocol tests are
preserved unchanged in the original-layout archive."""
import json
import unittest
from pathlib import Path
from benchmark.milestones import REGISTRY, VARIANTS, load_config
from benchmark.public_milestones import MANIFEST, SNAPSHOT
from phase_e_tools import sha256

ROOT=Path(__file__).resolve().parents[1]

class FinalBenchmarkTests(unittest.TestCase):
    def test_qualified_snapshot_digest(self):
        self.assertEqual(sha256(SNAPSHOT),json.loads(MANIFEST.read_text())['sha256'])

    def test_complete_saved_benchmark(self):
        reference=json.loads((ROOT/'benchmark/release_reference.json').read_text())
        final=ROOT/'results'/reference['final_public']['file']
        self.assertEqual(sha256(final),reference['final_public']['sha256'])
        result=json.loads(final.read_text())
        self.assertTrue(result['complete'] and result['summary']['all_exact'] and result['historical_evidence_unchanged'])
        self.assertEqual(tuple(result['settings']['variants']),VARIANTS)
        self.assertEqual(set(REGISTRY),set(VARIANTS));self.assertEqual(len(VARIANTS),17)
        self.assertEqual(sum(len(rows) for groups in result['workloads'].values() for rows in groups.values()),102)
        for groups in result['workloads'].values():
            self.assertEqual(set(groups),set(VARIANTS))
            for rows in groups.values():self.assertEqual(len(rows),3);self.assertTrue(all(r['exact'] and not r['errors'] for r in rows))
        self.assertEqual(load_config()['f12_plan']['expected_capture_count'],57)

if __name__=='__main__':unittest.main()
