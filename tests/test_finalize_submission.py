"""CPU-only final release review and publication tests, no new GPU measurements."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark import finalize_submission as release
from benchmark import public_submission_isolated as isolated
from phase_e_tools import ValidationError, sha256


class ReleaseAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = release.CANDIDATE
        cls.result = release.validate_evidence(release.QUALIFICATION, release.DIAGNOSTICS, cls.raw)
        # Keep testing the historical exception policy against the preserved
        # review, without attempting to reinterpret old trials with new code.
        old = release.verify_previous_acceptance()
        cls.old_result = dict(cls.result, review=old['original_timing_review'],
                              diagnostics=old['diagnostics'], original_release_ready=False,
                              raw=old['source_candidate'], summary=old['summary'])
        cls.approval = cls.old_result['diagnostics']['sha256']

    def test_real_isolated_evidence(self):
        self.assertEqual(self.result['exact_replays'],18)
        self.assertEqual(self.result['exact_requests'],216)
        self.assertEqual(self.result['numerical'],dict(workloads=25,ties=20,fixed=3))
        self.assertTrue(self.result['original_release_ready'])
        self.assertTrue(self.result['review']['passed'])
        self.assertEqual(len(release.public_and_hard_limits(self.result)),5)
        self.assertTrue(all(c['passed'] for c in self.result['review']['checks']))
        self.assertEqual({(c['workload'], c['metric']) for c in self.old_result['review']['checks'] if not c['passed']},release.TTFT_ONLY)
        self.assertEqual(release.review_exception(self.result),[])
        with self.assertRaisesRegex(ValidationError,'no exception'):
            release.review_exception(self.result,self.result['diagnostics']['sha256'],'unnecessary')

    def test_requires_explicit_hash_bound_acceptance(self):
        for approval, reason in ((None,None),('wrong','reason'),(self.approval,'')):
            with self.subTest(approval=approval,reason=reason):
                with self.assertRaisesRegex(ValidationError,'Explicit acceptance'):
                    release.review_exception(self.old_result,approval,reason)
        receipt = release.make_receipt(self.old_result,self.approval,'Test approval only','test timestamp')
        self.assertTrue(receipt['accepted'])
        self.assertFalse(receipt['historical_review_passed'])
        self.assertFalse(receipt['original_release_ready'])
        self.assertEqual(len(receipt['accepted_ttft_deviations']),2)
        self.assertEqual(receipt['practice_sha256'],self.old_result['raw']['sha256'])

    def test_cannot_waive_other_timing_or_memory_gate(self):
        changed=copy.deepcopy(self.old_result)
        next(c for c in changed['review']['checks'] if c['metric']=='makespan_ms')['passed']=False
        with self.assertRaisesRegex(ValidationError,'Only historical TTFT'):
            release.review_exception(changed,self.approval,'test')
        changed=copy.deepcopy(self.old_result)
        next(c for c in changed['review']['checks'] if c['metric']=='peak_reserved_mib')['passed']=False
        with self.assertRaisesRegex(ValidationError,'Hard VRAM'):
            release.review_exception(changed,self.approval,'test')
        changed=copy.deepcopy(self.old_result)
        failed=next(c for c in changed['review']['checks'] if not c['passed'])
        failed['current']=failed['review_limit']+100
        with self.assertRaisesRegex(ValidationError,'too large'):
            release.review_exception(changed,self.approval,'test')
        changed=copy.deepcopy(self.old_result)
        changed['summary'][0]['latency_eligible']=False
        with self.assertRaisesRegex(ValidationError,'Public exactness'):
            release.review_exception(changed,self.approval,'test')

    def test_wrong_raw_candidate_rejected(self):
        with self.assertRaisesRegex(ValidationError,'Raw public data hash mismatch'):
            release.validate_evidence(release.QUALIFICATION,release.DIAGNOSTICS,release.QUALIFICATION.with_name('f12_submission_20270101T115050921962Z.practice_candidate.json'))

    def test_publish_exact_bytes_and_refuse_unknown_output(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(release,'RESULTS',Path(temp)):
            src=Path(temp)/'candidate.json';dst=Path(temp)/'practice.json'
            src.write_bytes(b'{"candidate": true}\n');dst.write_bytes(b'historical')
            expected=sha256(src);old=sha256(dst)
            with self.assertRaisesRegex(ValidationError,'unexpected existing'):
                release.publish_bytes(src,dst,expected)
            self.assertEqual(sha256(dst),old)
            release.publish_bytes(src,dst,expected,allow_current=old)
            self.assertEqual(dst.read_bytes(),src.read_bytes())
            release.publish_bytes(src,dst,expected)  # idempotent exact content

    def test_existing_acceptance_verifies_when_present(self):
        if release.ACCEPTANCE.exists():
            r=release.verify_receipt()
            self.assertTrue(r['accepted'])
            self.assertTrue(r['historical_review_passed'])
            self.assertEqual(r['accepted_ttft_deviations'],[])
            self.assertEqual(r['supersedes'],release.evidence(release.PREVIOUS_ACCEPTANCE))
            self.assertEqual(sha256(release.PRACTICE),sha256(self.raw))
            if release.CLEANUP.exists():
                self.assertTrue(release.verify_cleanup(r)['complete'])

    def test_strict_promotion_is_idempotent(self):
        old = sha256(release.ACCEPTANCE)
        self.assertTrue(release.promote(release.QUALIFICATION,release.DIAGNOSTICS,self.raw)['accepted'])
        self.assertEqual(sha256(release.ACCEPTANCE),old)


if __name__=='__main__':
    unittest.main()
