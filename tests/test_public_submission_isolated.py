"""CPU-only checks of the isolated benchmark harness, not new GPU evidence.

Synthetic worker envelopes use archived real public token streams/timings to
exercise validation and publication. No model is loaded and no release file
or checkpoint in results/ is written by the tests.
"""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from benchmark import public_submission_isolated as iso
from phase_e_tools import ValidationError, read_json, sha256, validate_trial, write_json


INVENTORY = dict(prefill=24, verify=30, folded=3, graph_count=57, legacy_q1=0, legacy_groups=0)


def owner(generation=2):
    return dict(generation=generation, capture_wall_ms=7000., inventory=copy.deepcopy(INVENTORY))


def owner_row(generation=2):
    return dict(stats=dict(release_inventory=copy.deepcopy(INVENTORY)),
                host_timing=dict(owner_before=owner(generation), owner_after=owner(generation)))


class IsolationTests(unittest.TestCase):
    def test_worker_schedule(self):
        self.assertEqual(set(iso.worker_order(12)), set(iso.VARIANTS))
        self.assertEqual(iso.worker_order(12), iso.worker_order(12))
        self.assertEqual(iso.worker_order(iso.SEED), ['optimized', 'ablation', 'baseline'])
        self.assertTrue(all(iso.worker_order(seed)[-1]=='baseline' for seed in range(20)))
        self.assertEqual(iso.workload_order('pressure', 0), ('pressure', 'burst'))
        self.assertEqual(iso.workload_order('pressure', 1), ('burst', 'pressure'))

    def test_owner_stability_and_baseline_isolation(self):
        self.assertEqual(iso.owner_check(owner_row(), 'optimized', None), owner())
        self.assertEqual(iso.owner_check(owner_row(4), 'ablation', owner()), owner(4))
        with self.assertRaisesRegex(ValidationError, 'recreated'):
            iso.owner_check(owner_row(2), 'optimized', owner(4))
        row = owner_row(4)
        row['host_timing']['owner_before']['capture_wall_ms'] = 7001.
        row['host_timing']['owner_after']['capture_wall_ms'] = 7001.
        with self.assertRaisesRegex(ValidationError, 'changed between'):
            iso.owner_check(row, 'optimized', owner())
        row['host_timing']['owner_after']['capture_wall_ms'] += 1
        with self.assertRaisesRegex(ValidationError, 'changed during'):
            iso.owner_check(row, 'optimized', owner())
        with self.assertRaisesRegex(ValidationError, 'contaminated'):
            iso.owner_check(owner_row(), 'baseline', None)
        self.assertIsNone(iso.owner_check(dict(host_timing=dict(owner_before=None, owner_after=None)), 'baseline', None))

    def test_telemetry_brackets_replay_and_only_one_cooldown(self):
        order = []
        def telemetry():
            order.append('telemetry')
            return dict(ok=True)
        def replay(*args, **kwargs):
            order.append('replay')
            self.assertEqual(args[-1], 0.)
            return owner_row()
        with patch.object(iso, 'gpu_telemetry', side_effect=telemetry), \
             patch.object(iso.frozen, 'replay', side_effect=replay), \
             patch.object(iso.time, 'sleep', side_effect=lambda s: order.append(('sleep', s))):
            row, final = iso.run_one(None, 'optimized', dict(requests=[], expected={}), 'canary', 1.5, None)
        self.assertEqual(final, owner())
        self.assertEqual(order, ['telemetry', 'replay', 'telemetry', ('sleep', 1.5)])
        self.assertEqual(row['gpu_telemetry']['scope'], 'outside-driver-replay')

    def test_missing_telemetry_is_explicit_not_a_false_zero(self):
        with patch('benchmark.public_submission_isolated.subprocess.run', side_effect=FileNotFoundError('nvidia-smi')):
            self.assertFalse(iso.gpu_telemetry()['ok'])
        with patch('benchmark.public_submission_isolated.subprocess.run', return_value=NS(returncode=0, stdout='1350, 77, N/A, 5001\n', stderr='')):
            sample = iso.gpu_telemetry()
            self.assertFalse(sample['ok'])
            self.assertEqual(sample['values']['clocks.current.sm'], 1350.)
            self.assertIsNone(sample['values']['power.draw'])

    def test_preflight_refuses_reuse_and_nonhistorical_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(iso, 'RESULTS', Path(tmp)):
            root = Path(tmp)
            args = NS(qualification=root/'qualified.json', diagnostics=root/'retry.json',
                      out=root/'practice.json', stage='benchmark', worker=None, cooldown_s=1.5)
            with self.assertRaisesRegex(ValidationError, 'checkpoint missing'):
                iso.preflight(args)
            args.qualification.write_text('{}')
            paths = iso.preflight(args)
            paths['candidate'].write_text('{}')
            with self.assertRaisesRegex(ValidationError, 'overwrite evidence'):
                iso.preflight(args)
            paths['candidate'].unlink()
            args.out.write_text('new result')
            with self.assertRaisesRegex(ValidationError, 'non-historical output'):
                iso.preflight(args)


class ArchivedFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.digest = iso.frozen.verified_reference()
        cls.source_digest = iso.runner_digest()
        cls.history = read_json(iso.ROOT/'results'/cls.ref['final_public']['file'])['workloads']

    def row(self, variant, family, index, generation, *, bad_memory=False):
        # Mock worker records: public timings and tokens are archived, while the
        # owner metadata/ablation dispatch flags below are synthetic test inputs.
        arm = 'v0' if variant == 'baseline' else iso.frozen.OPTIMIZED
        data = self.history['burst' if family == 'canary' else family][arm][index]
        row = dict(result=copy.deepcopy(data['result']), exact=True, stats=copy.deepcopy(data['stats']))
        if family == 'canary':
            expected = self.ref['cases'][family]['expected']
            row['result'] = dict(token_ids=expected, scheduled_arrival_ms={'canary':0},
                                 commit_ms={'canary':[10.,20.,30.,40.]}, peak_allocated_mib=3000.)
        if variant != 'baseline':
            stats = row['stats']
            stats.update(release_variant=iso.frozen.OPTIMIZED if variant == 'optimized' else iso.frozen.ABLATION,
                         release_inventory=copy.deepcopy(INVENTORY))
            if family == 'canary':
                stats.update(final_prefill_calls=1, final_prefill_logit_rows=1, **self.ref['cases']['canary']['recovery'])
            if variant == 'ablation':
                stats['f9_verify_graph_calls'] = 0
                stats['f9_actual_eager_verify_calls'] = stats['verify_calls']
                for event in stats['f9_verify_events']:
                    event['graph'] = False
        else:
            row['stats'] = {}
        resident = None if variant == 'baseline' else owner(generation)
        reserved = 4200. if bad_memory and variant == 'optimized' and family == 'pressure' else data['metrics']['peak_reserved_mib']
        row['host_timing'] = dict(owner_before=resident, owner_after=copy.deepcopy(resident),
                                  after=dict(peak_reserved_mib=reserved))
        row['gpu_telemetry'] = dict(before=dict(ok=False), after=dict(ok=False), scope='outside-driver-replay')
        metrics = validate_trial(row['result'], self.ref['cases'][family]['requests'],
                                 'burst' if family == 'canary' else family, 'synthetic fixture')
        row['metrics'] = dict(metrics, exact_request_fraction=1., peak_reserved_mib=reserved)
        return row

    def worker(self, variant, first, qualification_digest, *, bad_memory=False):
        report = dict(mode=iso.MODE, complete=True, variant=variant, pid=iso.VARIANTS.index(variant)+1,
                      manifest_sha256=self.digest, qualification_sha256=qualification_digest,
                      runner_sha256=self.source_digest, environment=self.ref['environment'],
                      cooldown_s=1.5, first_workload=first, thread_environment=dict.fromkeys(iso.THREAD_ENV,'1'),
                      canary=self.row(variant,'canary',0,2), warmups={}, trials={f:[] for f in iso.WORKLOADS})
        generation = 2
        for family in iso.workload_order(first, 0):
            generation += 2
            report['warmups'][family] = self.row(variant,family,0,generation)
        for index in range(3):
            for family in iso.workload_order(first, index):
                generation += 2
                row = self.row(variant,family,index,generation,bad_memory=bad_memory)
                row['trial'] = index+1
                report['trials'][family].append(row)
        report['owner_final'] = None if variant == 'baseline' else owner(generation)
        return report

    def test_validate_worker_rejects_token_mutation_and_generation_reset(self):
        w = self.worker('optimized','burst','mock-checkpoint')
        validate = lambda: iso.validate_worker(w,self.ref,'optimized','burst',self.digest,'mock-checkpoint',self.source_digest,1.5)
        validate()
        row = w['trials']['pressure'][1]
        row['host_timing']['owner_before']['generation'] = 2
        row['host_timing']['owner_after']['generation'] = 2
        with self.assertRaisesRegex(ValidationError, 'recreated'):
            validate()
        w = self.worker('optimized','burst','mock-checkpoint')
        tokens = next(iter(w['trials']['burst'][0]['result']['token_ids'].values()))
        tokens[0] += 1
        with self.assertRaises(ValidationError):
            validate()

    def exercise_parent(self, *, bad_memory):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = NS(qualification=folder/'numerical.json', diagnostics=folder/'retry.json',
                      out=folder/'practice.json', seed=iso.SEED, cooldown_s=1.5)
            args.qualification.write_text('synthetic checkpoint for test only')
            q_digest = sha256(args.qualification)
            paths = iso.paths_for(args.diagnostics)
            calls = []
            if bad_memory:
                args.out.write_text('historical-practice-must-not-change')

            def spawn(cmd, **kwargs):
                variant = cmd[cmd.index('--worker')+1]
                first = cmd[cmd.index('--first-workload')+1]
                calls.append(variant)
                self.assertEqual(kwargs['cwd'], iso.ROOT)
                self.assertTrue(all(kwargs['env'][k]=='1' for k in iso.THREAD_ENV))
                write_json(paths['workers']/(variant+'.json'),self.worker(variant,first,q_digest,bad_memory=bad_memory))
                return NS(returncode=0)

            # Only the GPU subprocess and unavailable real integration checkpoint
            # are mocked; exercise the actual parent validation and release gate.
            with patch.object(iso.subprocess,'run',side_effect=spawn), \
                 patch.object(iso.frozen,'validate_qualification'), \
                 patch.object(iso.frozen,'print_summary'), patch.object(iso,'print_summary'):
                iso.benchmark(args,self.ref,self.digest,q_digest,self.source_digest,paths)
                d = read_json(args.diagnostics)
                self.assertEqual(calls,iso.worker_order(iso.SEED))
                self.assertEqual(d['exact_replays'],18)
                self.assertTrue(d['complete'])
                self.assertFalse(paths['partial'].exists())
                self.assertEqual(d['release_ready'],not bad_memory)
                if bad_memory:
                    self.assertEqual(args.out.read_text(),'historical-practice-must-not-change')
                    self.assertEqual(sha256(paths['candidate']),d['practice_sha256'])
                    self.assertFalse(d['timing_review']['passed'])
                else:
                    self.assertFalse(paths['candidate'].exists())
                    self.assertEqual(sha256(args.out),d['practice_sha256'])
                    iso.validate_output(args,self.ref,self.digest,q_digest,self.source_digest)
                    worker = paths['workers']/'optimized.json'
                    worker.write_text(worker.read_text()+'\n')
                    with self.assertRaisesRegex(ValidationError,'changed worker evidence'):
                        iso.validate_output(args,self.ref,self.digest,q_digest,self.source_digest)

    def test_parent_pass_publishes_and_validates(self):
        self.exercise_parent(bad_memory=False)

    def test_parent_fail_preserves_existing_practice(self):
        self.exercise_parent(bad_memory=True)

    def test_worker_failure_writes_partial_without_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = NS(qualification=folder/'numerical.json', diagnostics=folder/'retry.json',
                      out=folder/'practice.json', seed=iso.SEED, cooldown_s=1.5)
            args.qualification.write_text('synthetic checkpoint for test only')
            args.out.write_text('historical-practice-must-not-change')
            paths = iso.paths_for(args.diagnostics)
            with patch.object(iso.subprocess,'run',return_value=NS(returncode=1)):
                with self.assertRaisesRegex(ValidationError,'worker failed'):
                    iso.benchmark(args,self.ref,self.digest,sha256(args.qualification),self.source_digest,paths)
            progress = read_json(paths['partial'])
            self.assertFalse(progress['complete'])
            self.assertFalse(progress['release_ready'])
            self.assertFalse(args.diagnostics.exists())
            self.assertFalse(paths['candidate'].exists())
            self.assertEqual(args.out.read_text(),'historical-practice-must-not-change')


if __name__ == '__main__':
    unittest.main()
