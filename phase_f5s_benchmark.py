"""F.5S.4 host-controlled benchmark retry, against the unchanged F.5S checkpoint.

Keep the numerical runner and all its fingerprinted sources byte-identical.
Use its replay factory, exactness checks and the same A/A/promotion policies.
This entrypoint changes only measurement setup, teardown and diagnostics.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import time
import traceback

from phase_e_tools import read_json, sha256, write_json
from phase_f41_tools import digest
from phase_f5_requalify import gpu_telemetry
from phase_f5s_qualify import ROOT, fingerprints, make_cases, replay_f5s, validate_numerical
from phase_f_tools import load_pinned
from src.execution.f5r_policy import AA_PAIRS, COOLDOWN_S, FAMILIES, TRIALS, calibration, exact_trial, valid_number
from src.execution.f5s_policy import (CANONICAL, CANONICAL_LOGITS, FROZEN, VARIANTS, HELDOUT_SEEDS,
    benchmark_summary, reference_order)


THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')
THERMAL_TOLERANCE_C = 1.0
THERMAL_SAMPLES = 3  # two consecutive warmup intervals, not one lucky reading
MAX_EXTRA_WARMUPS = 8


def configure_threads():
    """Run in the fresh subprocess, before importing torch or loading weights."""
    old = {key: os.environ.get(key) for key in THREAD_ENV}
    for key in THREAD_ENV:
        os.environ[key] = '1'
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actual = dict(intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads())
    if actual != dict(intraop=1, interop=1):
        raise RuntimeError(f'CPU thread controls did not take effect: {actual}')
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    return dict(previous_environment=old, environment={key: os.environ[key] for key in THREAD_ENV},
                torch_threads=actual, visible_cpu_count=os.cpu_count(), cpu_affinity=affinity)


def _read(path):
    try:
        return Path(path).read_text(encoding='utf-8').strip()
    except OSError:
        return None


def cgroup_cpu_snapshot():
    """Best-effort Linux cgroup v1/v2 CPU counters, read outside timing.

    Cgroup counters are group-wide, not exclusively attributable to this
    process. Missing or inaccessible counters are null, never fabricated zeros.
    """
    membership = _read('/proc/self/cgroup')
    if membership is None:
        return dict(ok=False, reason='cgroup membership unavailable')
    candidates = []
    for line in membership.splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        _, controllers, rel = parts
        rel = rel.lstrip('/')
        if not controllers:
            candidates.extend((Path('/sys/fs/cgroup') / rel, Path('/sys/fs/cgroup')))
        elif 'cpu' in controllers.split(','):
            for root in ('/sys/fs/cgroup/cpu,cpuacct', '/sys/fs/cgroup/cpu'):
                candidates.extend((Path(root) / rel, Path(root)))
    for directory in dict.fromkeys(candidates):
        path = directory / 'cpu.stat'
        text = _read(path)
        if text is None:
            continue
        counters = {}
        for line in text.splitlines():
            fields = line.split()
            if len(fields) == 2:
                try:
                    counters[fields[0]] = int(fields[1])
                except ValueError:
                    pass
        if counters:
            return dict(ok=True, path=str(path), counters=counters, cpu_max=_read(directory / 'cpu.max'),
                        cpu_cfs_quota_us=_read(directory / 'cpu.cfs_quota_us'),
                        cpu_cfs_period_us=_read(directory / 'cpu.cfs_period_us'))
    return dict(ok=False, reason='CPU cgroup counters unavailable')


def process_snapshot():
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(user_cpu_ms=r.ru_utime * 1000, system_cpu_ms=r.ru_stime * 1000,
                voluntary_context_switches=r.ru_nvcsw, involuntary_context_switches=r.ru_nivcsw,
                minor_page_faults=r.ru_minflt, major_page_faults=r.ru_majflt)


def counter_delta(before, after):
    if not before or not after:
        return None
    return {key: after[key]-value for key,value in before.items()
            if key in after and after[key]>=value}


def cgroup_delta(before, after):
    if not (before.get('ok') and after.get('ok') and before['path']==after['path']):
        return None
    d = counter_delta(before['counters'], after['counters'])
    if d is not None:
        # v2 uses microseconds; v1 throttled_time uses nanoseconds.
        d['throttled_ms'] = (d['throttled_usec']/1000 if 'throttled_usec' in d else
                             d['throttled_time']/1e6 if 'throttled_time' in d else None)
    return d


def collection_counts():
    return {str(i): r['collections'] for i,r in enumerate(gc.get_stats())}


class HostWindow:
    """Bracket the measured replay via its existing before/after hooks.

    The interval includes the small driver setup/check/return overhead around
    practice.run_replay's own makespan. GC collection, GPU telemetry, JSON
    writes, warmup engine construction and cooldown are outside both clocks.
    """
    def __init__(self):
        self.active = False
        self.prior_gc = None
        self.data = dict(complete=False, window='measured-engine-hook-to-replay-return')

    def begin(self):
        if self.active or self.prior_gc is not None:
            raise RuntimeError('Host window started twice')
        self.prior_gc = gc.isenabled()
        try:
            start = time.perf_counter_ns()
            collected = gc.collect()
            self.data.update(gc_enabled_before=self.prior_gc, gc_precollected=collected,
                             gc_precollect_ms=(time.perf_counter_ns()-start)/1e6,
                             cgroup_before=cgroup_cpu_snapshot(), process_before=process_snapshot())
            gc.disable()
            self.gc_start = collection_counts()
            self.wall_start = time.perf_counter_ns()
            self.cpu_start = time.process_time_ns()
            self.thread_start = time.thread_time_ns()
            self.active = True
        except BaseException:
            self.restore()
            raise

    def restore(self):
        if self.prior_gc is not None:
            if self.prior_gc:
                gc.enable()
            else:
                gc.disable()
            self.prior_gc = None

    def finish(self, *, completed):
        if not self.active:
            self.restore()
            return
        try:
            thread_end = time.thread_time_ns()
            cpu_end = time.process_time_ns()
            wall_end = time.perf_counter_ns()
            enabled = gc.isenabled()
            counts = counter_delta(self.gc_start, collection_counts())
            wall = (wall_end-self.wall_start)/1e6
            cpu = (cpu_end-self.cpu_start)/1e6
            self.data.update(complete=bool(completed), wall_ms=wall, process_cpu_ms=cpu,
                main_thread_cpu_ms=(thread_end-self.thread_start)/1e6,
                process_cpu_over_wall=cpu/wall if wall>0 else None,
                gc_enabled_at_end=enabled, gc_collections_during=counts,
                gc_control_ok=not enabled and counts is not None and not any(counts.values()),
                cgroup_after=cgroup_cpu_snapshot(), process_after=process_snapshot())
            self.data['cgroup_delta'] = cgroup_delta(self.data['cgroup_before'], self.data['cgroup_after'])
            self.data['process_delta'] = counter_delta(self.data['process_before'], self.data['process_after'])
        finally:
            self.active = False
            self.restore()


def run_one(ctx,label,rows,refs,variant,cooldown):
    """One symmetric replay path for all A/A and candidate arms."""
    import torch
    telemetry = {}
    window = HostWindow()

    def before():
        torch.cuda.synchronize()
        telemetry['before'] = gpu_telemetry()
        window.begin()

    def after():
        window.finish(completed=True)
        torch.cuda.synchronize()
        telemetry['after'] = gpu_telemetry()

    try:
        row = replay_f5s(ctx,label,rows,refs,variant,None,before_timed=before,after_timed=after,capture_failure=True)
        # Same final-logit accounting as the qualified F.5S runner.
        if variant in VARIANTS and row.get('stats'):
            stats=row['stats']; selective=variant==CANONICAL_LOGITS; logit_rows=stats.get('final_prefill_logit_rows')
            if (stats.get('phase_f_options',{}).get('selective_logits') is not selective or
                stats.get('final_prefill_calls')!=len(rows) or not isinstance(logit_rows,int) or
                (selective and logit_rows!=len(rows)) or
                (not selective and (logit_rows<len(rows) or stats.get('final_prefill_logits_avoided')!=0))):
                row['errors'].append(dict(telemetry_invariant='canonical_final_logits_accounting'))
        row['exact'] = not row['errors']
        row['gpu_telemetry'] = telemetry
        row['host_timing'] = window.data
        return row
    finally:
        # Always restore the original GC state, including replay exceptions.
        try:
            window.finish(completed=False)
        finally:
            torch.cuda.synchronize()
            if 'before' not in telemetry:
                telemetry['before'] = dict(ok=False,gpus=[],error='Timed engine was not reached')
            if 'after' not in telemetry:
                telemetry['after'] = gpu_telemetry()
            time.sleep(cooldown)


def host_valid(row):
    host = row.get('host_timing', {})
    return bool(host.get('complete') and host.get('gc_control_ok') and
                all(valid_number(host.get(key)) for key in ('wall_ms','process_cpu_ms','main_thread_cpu_ms')))


def temperature(row):
    snap = row.get('gpu_telemetry', {}).get('after', {})
    gpus = snap.get('gpus', [])
    value = gpus[0].get('temperature.gpu') if snap.get('ok') and len(gpus)==1 else None
    return value if valid_number(value) and value<=110 else None


def temperature_plateau(samples):
    last = samples[-THERMAL_SAMPLES:]
    return (len(last)==THERMAL_SAMPLES and all(valid_number(t) for t in last) and
            max(last)-min(last)<=THERMAL_TOLERANCE_C)


def host_pair_diagnostics(pairs):
    rows=[]
    for family, group in pairs.items():
        for i,pair in enumerate(group,1):
            a,b=pair['a'],pair['b']
            if not all(valid_number((r.get('metrics') or {}).get('makespan_ms')) for r in (a,b)):
                continue
            slow,fast=('a','b') if a['metrics']['makespan_ms']>=b['metrics']['makespan_ms'] else ('b','a')
            s,f=pair[slow],pair[fast]; sh,fh=s.get('host_timing',{}),f.get('host_timing',{})
            def delta(x,y): return x-y if valid_number(x) and valid_number(y) else None
            def throttle(h): return (h.get('cgroup_delta') or {}).get('throttled_ms')
            rows.append(dict(workload=family,round=i,order=pair['order'],slow_arm=slow,
                slow_position=pair['order'].index(slow),makespan_delta_ms=s['metrics']['makespan_ms']-f['metrics']['makespan_ms'],
                host_wall_delta_ms=delta(sh.get('wall_ms'),fh.get('wall_ms')),
                process_cpu_delta_ms=delta(sh.get('process_cpu_ms'),fh.get('process_cpu_ms')),
                main_thread_cpu_delta_ms=delta(sh.get('main_thread_cpu_ms'),fh.get('main_thread_cpu_ms')),
                cgroup_throttled_delta_ms=delta(throttle(sh),throttle(fh))))
    return rows


def stop(report,decision):
    report.update(phase='finished',complete=True,decision=decision,
                  summary=dict(complete=False,auto_promoted=False,decision=decision))


def benchmark_stage(args,report,ctx,cases,canary,checkpoint):
    n,summary=validate_numerical(args.numerical,report['fingerprints'],report['environment'],cases,canary)
    refs=n['oracle_token_ids']
    report.update(numerical_sha256=sha256(args.numerical),numerical_evidence_sha256=n['numerical_evidence_sha256'],
                  oracle_sha256=n['oracle_sha256'],numerical_summary=summary,variants=list(VARIANTS),
                  historical_reference=FROZEN,oracle_regenerated=False,phase='discarded-warmups')
    checkpoint()
    for f in FAMILIES:
        row=run_one(ctx,f,cases[f],refs[f],CANONICAL,args.cooldown_s)
        report['discarded_warmups'][f]=row; checkpoint()
        if not exact_trial(row,refs[f]): stop(report,'blocked-warmup-inexact'); return
        if not host_valid(row): stop(report,'blocked-host-controls'); return
    # Bounded thermal soak: repeat the same full cold workload. Use post-replay
    # samples, not differing workload temperatures or a hard-coded hot target.
    report['phase']='thermal-warmups'; extra=report['thermal_warmups']=[]
    f='cold-no-prefix'; samples=[temperature(report['discarded_warmups'][f])]
    thermal=report['thermal_soak']=dict(temperature_samples_c=samples,required_samples=THERMAL_SAMPLES,
        tolerance_c=THERMAL_TOLERANCE_C,max_extra_warmups=args.max_extra_warmups,stable=False)
    if samples[0] is None: stop(report,'repeat-thermal-telemetry'); return
    for _ in range(args.max_extra_warmups):
        if temperature_plateau(samples): break
        row=run_one(ctx,f,cases[f],refs[f],CANONICAL,args.cooldown_s)
        extra.append(row); samples.append(temperature(row)); checkpoint()
        if not exact_trial(row,refs[f]): stop(report,'blocked-warmup-inexact'); return
        if not host_valid(row): stop(report,'blocked-host-controls'); return
        if samples[-1] is None: stop(report,'repeat-thermal-telemetry'); return
    thermal['stable']=temperature_plateau(samples)
    print('THERMAL SOAK',json.dumps(thermal),flush=True); checkpoint()
    if not thermal['stable']: stop(report,'repeat-thermal-warmup'); return
    rng=random.Random(args.seed); report['phase']='calibration'; pairs=report['calibration_pairs']={f:[] for f in FAMILIES}
    for i in range(args.aa_pairs):
        families=list(FAMILIES); rng.shuffle(families); order=['a','b'] if i%2==0 else ['b','a']
        for f in families:
            pair=dict(order=order)
            for name in order:
                # Neither arm name nor round reaches the engine or replay setup.
                row=run_one(ctx,f,cases[f],refs[f],CANONICAL,args.cooldown_s)
                row['exact']=exact_trial(row,refs[f]); pair[name]=row
            pairs[f].append(pair); checkpoint()  # no JSON serialization between A/A arms
    cal=calibration(pairs,args.aa_pairs); report.update(calibration=cal,calibration_sha256=digest(cal),
        calibration_host_pairs=host_pair_diagnostics(pairs)); checkpoint()
    print('LOCKED CALIBRATION',json.dumps(cal,indent=2),flush=True)
    if not all(host_valid(pair[arm]) for group in pairs.values() for pair in group for arm in ('a','b')):
        stop(report,'blocked-host-controls'); return
    if not cal['passed']: stop(report,'repeat-noisy-calibration'); return
    report['phase']='benchmark'; report['orders']={f:[] for f in FAMILIES}
    groups=report['workloads']={f:{v:[] for v in (*VARIANTS,FROZEN)} for f in FAMILIES}
    for i in range(args.trials):
        families=list(FAMILIES); rng.shuffle(families); order=reference_order(i)
        for f in families:
            report['orders'][f].append(order)
            for v in order:
                groups[f][v].append(run_one(ctx,f,cases[f],refs[f],v,args.cooldown_s))
            # Keep AB/BA adjacent, with identical teardown and no JSON writes
            # between candidates. Preserve reference-before/after order.
            checkpoint()
    if digest(report['calibration'])!=report['calibration_sha256']:
        raise RuntimeError('Calibration changed during benchmark')
    if not all(host_valid(row) for group in groups.values() for rows in group.values() for row in rows):
        stop(report,'blocked-host-controls'); return
    result=benchmark_summary(report,summary,refs)
    report.update(phase='finished',summary=result,complete=result['complete'],decision=result['decision'])
    print('BENCHMARK DECISION',json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('benchmark',),default='benchmark')
    p.add_argument('--numerical',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json'); p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--aa-pairs',type=int,default=AA_PAIRS); p.add_argument('--trials',type=int,default=TRIALS)
    p.add_argument('--cooldown-s',type=float,default=COOLDOWN_S); p.add_argument('--seed',type=int,default=55016)
    p.add_argument('--max-extra-warmups',type=int,default=MAX_EXTRA_WARMUPS); args=p.parse_args()
    if args.aa_pairs<8 or args.aa_pairs%2 or args.trials<8 or args.trials%4 or not 1.5<=args.cooldown_s<=10:
        p.error('Require >=8 even A/A pairs, >=8 trials in complete 4-round cycles, cooldown 1.5-10 s')
    if not THERMAL_SAMPLES-1<=args.max_extra_warmups<=MAX_EXTRA_WARMUPS:
        p.error(f'Extra warmups must be in {THERMAL_SAMPLES-1}..{MAX_EXTRA_WARMUPS}')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    report=dict(stage='benchmark',phase='starting',complete=False,auto_promoted=False,workloads={},calibration_pairs={},
        discarded_warmups={},fingerprints=fingerprints(args.inputs,args.canary),
        timing_harness=dict(name='f5s-host-controlled-v1',source_sha256=sha256(Path(__file__))),
        settings=dict(seed=args.seed,aa_pairs=args.aa_pairs,trials=args.trials,cooldown_s=args.cooldown_s,
                      max_extra_warmups=args.max_extra_warmups))
    try:
        report['thread_controls']=configure_threads()
        inputs,canary=read_json(args.inputs),read_json(args.canary); ctx,env=load_pinned(args)
        vocab=ctx.target.config.vocab_size; cases=make_cases(vocab,inputs,canary)
        report.update(environment=env,vocab_size=vocab,case_sha256=digest(cases),heldout_seeds=list(HELDOUT_SEEDS))
        benchmark_stage(args,report,ctx,cases,canary,lambda:write_json(args.out,report))
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally:
        write_json(args.out,report)


if __name__=='__main__': main()
