"""CPU-only tests of measurement controls (no model, CUDA or nvidia-smi)."""
import gc
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from phase_f5s_benchmark import (HostWindow, benchmark_stage, cgroup_delta, configure_threads,
    host_pair_diagnostics, host_valid, run_one, temperature_plateau)
from src.execution.f5r_policy import FAMILIES
from src.execution.f5s_policy import CANONICAL, CANONICAL_LOGITS, VARIANTS, numerical_summary
from tests.test_f5s_policy import numerical_fixture, trial


def gpu(temp=76.):
    return dict(ok=True,gpus=[{'temperature.gpu':temp}])


def measured(v=CANONICAL,temp=76.,*,valid=True,exact=True):
    r=trial(ttft=940. if v==CANONICAL_LOGITS else 1000.,exact=exact)
    r.update(gpu_telemetry=dict(before=gpu(temp),after=gpu(temp)),host_timing=dict(
        complete=valid,gc_control_ok=True,wall_ms=2001.,process_cpu_ms=1500.,main_thread_cpu_ms=1400.))
    return r


class TestHostWindow(unittest.TestCase):
    def test_gc_suppressed_and_prior_state_restored(self):
        original=gc.isenabled()
        try:
            for enabled in (True,False):
                (gc.enable if enabled else gc.disable)()
                w=HostWindow(); w.begin()
                self.assertFalse(gc.isenabled())
                w.finish(completed=True)
                self.assertEqual(gc.isenabled(),enabled)
                self.assertTrue(host_valid({'host_timing':w.data}))
                self.assertGreaterEqual(w.data['process_cpu_ms'],0.)
                self.assertEqual(sum(w.data['gc_collections_during'].values()),0)
        finally:
            (gc.enable if original else gc.disable)()

    def test_explicit_gc_inside_window_is_not_valid(self):
        w=HostWindow(); w.begin()
        try:
            gc.collect()
        finally:
            w.finish(completed=True)
        self.assertFalse(host_valid({'host_timing':w.data}))

    def test_replay_error_restores_gc_and_cools_down(self):
        prior=gc.isenabled(); fake=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
        def fail(*args,**kwargs):
            kwargs['before_timed'](); self.assertFalse(gc.isenabled()); raise RuntimeError('replay failed')
        with patch.dict(sys.modules,{'torch':fake}),patch('phase_f5s_benchmark.replay_f5s',side_effect=fail),\
             patch('phase_f5s_benchmark.gpu_telemetry',return_value=gpu()),patch('phase_f5s_benchmark.time.sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError,'replay failed'):
                run_one(None,'burst',[],{},CANONICAL,1.5)
            self.assertEqual(gc.isenabled(),prior); sleep.assert_called_once_with(1.5)

    def test_replay_hooks_use_same_exact_path_and_return_timing(self):
        fake=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None)); prior=gc.isenabled()
        def replay(ctx,label,rows,refs,variant,arm,**kw):
            self.assertIsNone(arm); self.assertTrue(kw['capture_failure'])
            kw['before_timed'](); self.assertFalse(gc.isenabled()); kw['after_timed']()
            r=trial(); r['stats'].update(phase_f_options={'selective_logits':False},final_prefill_calls=1,
                                        final_prefill_logit_rows=10,final_prefill_logits_avoided=0)
            return r
        with patch.dict(sys.modules,{'torch':fake}),patch('phase_f5s_benchmark.replay_f5s',side_effect=replay),\
             patch('phase_f5s_benchmark.gpu_telemetry',return_value=gpu()),patch('phase_f5s_benchmark.time.sleep'):
            row=run_one(None,'burst',[{}],{'r':[11]},CANONICAL,1.5)
        self.assertTrue(row['exact']); self.assertTrue(host_valid(row)); self.assertEqual(gc.isenabled(),prior)

    def test_cgroup_units_and_unavailable(self):
        def s(c,path='cpu.stat'): return dict(ok=True,path=path,counters=c)
        d=cgroup_delta(s({'throttled_usec':10000,'nr_throttled':1}),s({'throttled_usec':16500,'nr_throttled':3}))
        self.assertEqual(d['throttled_ms'],6.5); self.assertEqual(d['nr_throttled'],2)
        self.assertEqual(cgroup_delta(s({'throttled_time':1000}),s({'throttled_time':2001000}))['throttled_ms'],2.)
        self.assertIsNone(cgroup_delta(s({}),{'ok':False})); self.assertIsNone(cgroup_delta(s({}),s({},'different')))

    def test_threads_configured_and_reported(self):
        fake=SimpleNamespace(set_num_threads=lambda n:None,set_num_interop_threads=lambda n:None,
                             get_num_threads=lambda:1,get_num_interop_threads=lambda:1)
        with patch.dict(sys.modules,{'torch':fake}),patch.dict('os.environ',{'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'4'}):
            config=configure_threads()
            self.assertEqual(config['previous_environment'],{'OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'4'})
            self.assertEqual(config['environment'],{'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            self.assertEqual(config['torch_threads'],{'intraop':1,'interop':1})


class TestBenchmarkRetry(unittest.TestCase):
    def test_plateau_requires_three_valid_samples(self):
        self.assertFalse(temperature_plateau([75.,75.]))
        self.assertFalse(temperature_plateau([74.,75.,76.]))
        self.assertFalse(temperature_plateau([76.,None,76.]))
        self.assertTrue(temperature_plateau([68.,75.,76.,75.]))

    def run_stage(self,replay,*,cal_override=None,max_extra=8):
        n=numerical_fixture(); summary=numerical_summary(n)
        n.update(numerical_evidence_sha256='evidence',oracle_sha256='oracle')
        report=dict(fingerprints={},environment={},discarded_warmups={},settings={'trials':8})
        args=SimpleNamespace(numerical=Path('n.json'),cooldown_s=1.5,seed=1,aa_pairs=8,trials=8,max_extra_warmups=max_extra)
        cases={f:[{'request_id':'r'}] for f in FAMILIES}
        with patch('phase_f5s_benchmark.validate_numerical',return_value=(n,summary)),\
             patch('phase_f5s_benchmark.sha256',return_value='hash'),\
             patch('phase_f5s_benchmark.run_one',side_effect=replay) as mock,patch('builtins.print'),\
             patch('phase_f5s_qualify.oracle',side_effect=AssertionError('oracle in benchmark')):
            if cal_override is None:
                benchmark_stage(args,report,None,cases,{},lambda:None)
            else:
                with patch('phase_f5s_benchmark.calibration',return_value=cal_override):
                    benchmark_stage(args,report,None,cases,{},lambda:None)
            return report,mock.call_args_list

    def test_full_benchmark_preserves_gate_and_symmetric_aa(self):
        r,calls=self.run_stage(lambda ctx,f,rows,refs,v,cd:measured(v))
        self.assertEqual(len(calls),3+2+48+72)
        self.assertTrue(r['thermal_soak']['stable']); self.assertFalse(r['oracle_regenerated'])
        self.assertEqual(r['summary']['recommended_variant'],CANONICAL_LOGITS)
        self.assertTrue(all(c.args[4]==CANONICAL for c in calls[:53]))
        self.assertEqual(len(r['calibration_host_pairs']),24)
        for f in FAMILIES:
            self.assertEqual(len(r['calibration_pairs'][f]),8)
            self.assertEqual([p['order'] for p in r['calibration_pairs'][f]][:2],[['a','b'],['b','a']])
            self.assertTrue(all(len(r['workloads'][f][v])==8 for v in VARIANTS))

    def test_noisy_aa_stops_before_candidates(self):
        r,calls=self.run_stage(lambda ctx,f,rows,refs,v,cd:measured(v),cal_override={'passed':False})
        self.assertEqual(len(calls),3+2+48); self.assertEqual(r['decision'],'repeat-noisy-calibration')

    def test_bounded_thermal_soak_and_missing_telemetry(self):
        temps=iter([62.,64.,66.,68.,70.])
        r,calls=self.run_stage(lambda ctx,f,rows,refs,v,cd:measured(v,next(temps)),max_extra=2)
        self.assertEqual(len(calls),5); self.assertEqual(r['decision'],'repeat-thermal-warmup')
        def missing(ctx,f,rows,refs,v,cd):
            r=measured(v); r['gpu_telemetry']['after']={'ok':False,'gpus':[]}; return r
        r,calls=self.run_stage(missing)
        self.assertEqual(len(calls),3); self.assertEqual(r['decision'],'repeat-thermal-telemetry')

    def test_invalid_host_window_blocks_calibration_without_changing_tokens(self):
        r,calls=self.run_stage(lambda ctx,f,rows,refs,v,cd:measured(v,valid=False))
        self.assertEqual(len(calls),1); self.assertEqual(r['decision'],'blocked-host-controls')
        self.assertTrue(r['discarded_warmups']['burst']['exact'])

    def test_pair_diagnostics_keep_signed_cpu_difference_and_nulls(self):
        a,b=measured(),measured(); a['metrics']['makespan_ms']=2300.
        a['host_timing']['process_cpu_ms']=1490.; b['host_timing']['process_cpu_ms']=1500.
        rows=host_pair_diagnostics({'cold-no-prefix':[{'a':a,'b':b,'order':['b','a']}]})
        self.assertEqual(rows[0]['slow_position'],1); self.assertEqual(rows[0]['process_cpu_delta_ms'],-10.)
        self.assertIsNone(rows[0]['cgroup_throttled_delta_ms'])
        b['metrics']=None
        self.assertEqual(host_pair_diagnostics({'cold-no-prefix':[{'a':a,'b':b,'order':['b','a']}]}),[])


if __name__=='__main__': unittest.main()
