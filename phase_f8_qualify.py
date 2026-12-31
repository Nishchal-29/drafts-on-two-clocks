"""F.8: qualify exact direct-slot prefill graphs and benchmark end to end.

Pinned F.5S/F.6 oracle and F.7 evidence; one model runtime, no new oracles.
Standalone VRAM measurements precede interleaved timing. Never change
D.4.3, F.7, verification or the submission adapter.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gc
import json
from pathlib import Path
import random
from time import sleep
import traceback

from phase_e_tools import read_json, sha256, write_json
from phase_f41_tools import digest
from phase_f5_tools import replay
from phase_f5_requalify import gpu_telemetry
from phase_f5s_benchmark import HostWindow, configure_threads, host_valid
from phase_f5s_qualify import ROOT, make_cases, validate_numerical
from phase_f6_prefill_probe import (validate_f6_qualification, tie_results, verifier_audit,
                                    run_one as run_frozen)
from phase_f6_policy import capture_plan
from phase_f7_qualify import (f7_fingerprints, validate_qualification as validate_f7,
                              run_candidate as run_f7, segment_checks)
from phase_f_tools import load_pinned
from phase_f8_probe import probe_direct
from src.execution.f5r_audit import finish
from src.execution.f5r_policy import FAMILIES, exact_trial
from src.execution.f5s_policy import FROZEN, mismatch_details
from src.execution.f7_policy import SELECTIVE, candidate_plan
from src.execution.f8_policy import (DIRECT, DIRECT_A, DIRECT_B, ARMS, MEMORY_VARIANTS,
    critical_plan, select_direct, numerical_gate, order_for_round, standalone_memory_summary,
    benchmark_summary)

NEW_SRC=('src/execution/direct_prefill_graph.py','src/execution/f8_policy.py','src/phase_f8.py')
NEW_FILES=(*NEW_SRC,'phase_f8_probe.py','phase_f8_qualify.py')
ARCHIVE_PROBE='phase_f7_probe.py'


def historical_fingerprints(inputs,canary,root=ROOT):
    fp=f7_fingerprints(inputs,canary,root)
    files=dict(fp['historical']['prior']['source']['files'])
    for name in NEW_SRC: files.pop(name,None)
    fp['historical']['prior']['source']=dict(files=files,sha256=digest(files))
    return fp


def f8_fingerprints(inputs,canary,root=ROOT):
    return dict(historical=historical_fingerprints(inputs,canary,root),
                new_sources={name:sha256(Path(root)/name) for name in NEW_FILES})


def archive_f7_fingerprints(current,archived):
    """Only the old *probe driver* may differ; it is not executed by F.8.

    F.7 runtime/runner, older proofs, fixtures and oracle hashes are
    strictly verified. Validate the archived evidence digest against its
    originally recorded probe hash, and record any discrepancy explicitly.
    Its plan is empirical input, not fresh F.8 correctness evidence.
    """
    if set(current['new_sources'])!=set(archived['new_sources']):
        raise ValueError('Unexpected F.7 source manifest')
    expected=deepcopy(current)
    actual=current['new_sources'][ARCHIVE_PROBE]
    historical=archived['new_sources'][ARCHIVE_PROBE]
    expected['new_sources'][ARCHIVE_PROBE]=historical
    if expected!=archived:
        raise ValueError('F.7 runtime, runner or historical source hashes changed')
    return expected,dict(file=ARCHIVE_PROBE,current_sha256=actual,archived_sha256=historical,
                         changed=actual!=historical,used_as_historical_plan_only=True)


def select_history(project=ROOT,*,f5s_path=None,f6_path=None,f7_path=None):
    """Find and validate the complete hash-linked F.5S -> F.6 -> F.7 chain."""
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    current=historical_fingerprints(inputs,canary,project)
    input_data,canary_data=read_json(inputs),read_json(canary)
    paths7=[Path(f7_path)] if f7_path else sorted((project/'results').glob('phase_f7_*.json'),reverse=True)
    paths6=[Path(f6_path)] if f6_path else sorted((project/'results').glob('phase_f6_*.json'),reverse=True)
    paths5=[Path(f5s_path)] if f5s_path else sorted((project/'results').glob('phase_f5s_numerical_*.json'),reverse=True)
    matches5={sha256(p):p for p in paths5}; matches6={sha256(p):p for p in paths6}
    errors=[]
    for p7 in paths7:
        try:
            archived=read_json(p7)
            if archived.get('phase')!='finished' or not archived.get('complete'):
                raise ValueError('Incomplete F.7 proof')
            p5=matches5[archived['f5s_sha256']]; p6=matches6[archived['f6_sha256']]
            n5=read_json(p5); cases=make_cases(n5['vocab_size'],input_data,canary_data)
            fp7,provenance=archive_f7_fingerprints(current,archived['fingerprints'])
            fp6=fp7['historical']; env=archived['environment']
            prior,_=validate_numerical(p5,fp6['prior'],env,cases,canary_data)
            refs=prior['oracle_token_ids']
            n6=validate_f6_qualification(p6,dict(fingerprints=fp6,environment=env,
                f5s_checkpoint_sha256=sha256(p5),case_sha256=digest(cases),capture_plan=capture_plan(prior),
                oracle_tie_audit=prior['oracle_tie_audit']),refs)
            n7=validate_f7(p7,dict(fingerprints=fp7,environment=env,f5s_sha256=sha256(p5),
                f6_sha256=sha256(p6),case_sha256=digest(cases),
                candidate_plan=candidate_plan(n6['numerical'])),refs,prior)
            return (p5,p6,p7),prior,n7,cases,provenance
        except (KeyError,ValueError,TypeError,IndexError,OSError) as exc:
            errors.append(f'{p7.name}: {exc}')
    raise ValueError(f'No compatible F.7 numerical proof: {errors}')


def candidate_checks(row,requests,bank,numerical):
    checks=segment_checks(row,requests,bank,numerical,DIRECT)
    s=row['stats']; events=s['f8_dispatch_events']; direct=s['f8_direct_graph_events']
    shape=lambda e:(e['old'],e['chunk'],e['final'])
    ident=lambda e:(e['request_id'],e['old'],e['chunk'],e['final'])
    slot_ident=lambda e:(*ident(e),e['slot'])
    used=[e for e in events if e['route']!='eager']
    counts=Counter(e['route'] for e in events)
    checks.update(dispatch_count=len(events)==s['prefill_calls'],
        dispatch_matches_graph_calls=len(used)==s['prefill_graph_calls'],
        dispatch_histogram=dict(counts)==s['f8_dispatch'],
        direct_count=len(direct)==s['f8_direct_graph_calls']==counts['direct'],
        direct_events_identical=direct==[e for e in events if e['route']=='direct'],
        direct_slot_valid=all(bank.direct is not None and bank.direct.supports(shape(e),e['slot'])
                              for e in direct),
        route_valid=all(e['planned']==e['route']==bank.route(shape(e),e['slot']) for e in events),
        graph_events_match_dispatch=Counter(map(slot_ident,used))==Counter(map(slot_ident,s['prefill_graph_events'])),
        no_scheduler_pairs=s['f7_pair_steps']==0)
    if numerical:
        checks['dispatch_order_matches_prefill_audit']=[ident(e) for e in events]==[
            ident(e) for e in row.get('audit',{}).get('prefills',[])]
    return checks


def run_direct(ctx,label,requests,refs,short,bank,costs,cooldown,*,numerical=False):
    import torch
    from src.phase_f8 import make_phase_f8
    from src.phase_f7 import instrument_f7
    window=HostWindow(); telemetry={}
    def before():
        torch.cuda.synchronize(); telemetry['before']=gpu_telemetry(); window.begin()
    def after():
        window.finish(completed=True); torch.cuda.synchronize(); telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f8(c,v,short=short,bank=bank,costs=costs,cold_arm=cold_arm)
    try:
        row=replay(ctx,label,requests,refs,DIRECT,None,engine_factory=factory,selective_logits=True,
            before_timed=before,after_timed=after,factory_transform=instrument_f7 if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        errors=row['errors']
        if not host_valid(row): errors.append(dict(telemetry_invariant='host_window_complete'))
        if row['stats']:
            checks=candidate_checks(row,requests,bank,numerical)
            row['f8_checks']=checks
            errors.extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        if numerical: row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False)
        torch.cuda.synchronize(); sleep(cooldown)


def direct_tie_results(prior,rows,refs):
    out=tie_results(prior,rows,refs)
    for t in out:
        row=rows[t['workload']]
        rid=t['request_id']; audit=row.get('audit') or {}
        donors={d for restore in audit.get('prefix_restores',[]) if restore['request_id']==rid
                for d in restore['donors']}
        events=row.get('stats',{}).get('f8_direct_graph_events',[])
        t['direct_prefills']=[e for e in events if e['request_id']==rid]
        t['direct_donor_prefills']=[e for e in events if e['request_id'] in donors]
        t['direct_exposed']=bool(t['direct_prefills'] or t['direct_donor_prefills'])
    return out


def evidence_digest(report):
    fields=('fingerprints','history_sha256','archive_probe_provenance','environment','case_sha256',
            'short_selection','critical_plan','probe','selection','numerical','tie_results','numerical_gate')
    return digest(json.loads(json.dumps({k:report[k] for k in fields},allow_nan=False)))


def validate_qualification(path,report,refs,prior):
    n=read_json(path)
    for key in ('fingerprints','history_sha256','archive_probe_provenance','environment','case_sha256',
                'short_selection','critical_plan'):
        if n.get(key)!=report[key]: raise ValueError(f'F.8 proof mismatch: {key}')
    if n.get('numerical_sha256')!=evidence_digest(n): raise ValueError('F.8 evidence digest mismatch')
    if n['selection']!=select_direct(n['probe'],report['critical_plan']) or not n['selection']['keys']:
        raise ValueError('F.8 probe/selection mismatch')
    ties=direct_tie_results(prior,n['numerical'],refs)
    gate=numerical_gate(n['numerical'],refs,ties,n['selection'])
    if ties!=n['tie_results'] or gate!=n['numerical_gate'] or not gate['passed']:
        raise ValueError('F.8 numerical proof did not pass')
    return n


def snapshot():
    import torch
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,
                device_free_mib=free/2**20,device_total_mib=total/2**20)


def run(args,report,prior,previous,cases):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.prefill_graph import PrefillGraphBank
    from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
    from src.execution.direct_prefill_graph import DirectPrefillGraphBank, CombinedPrefillBank
    ctx,env=load_pinned(args)
    if env!=previous['environment'] or ctx.target.config.vocab_size!=prior['vocab_size']:
        raise ValueError('F.8 runtime differs from verified history')
    report.update(environment=env,case_sha256=digest(cases),oracle_regenerated=False,
                  critical_plan=critical_plan(previous),short_selection=previous['selection'])
    plan=report['critical_plan']; refs=prior['oracle_token_ids']; costs=report['short_selection']['costs_ms']
    checkpoint=lambda:write_json(args.out,report)
    cache,_=get_shared_graph_runtime(ctx.target,max_active=ctx.max_active,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    if ctx.max_active!=len(plan['slots']): raise ValueError('Unexpected physical slot count')
    short=direct=combined=None
    def cleanup():
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    try:
        if args.stage=='benchmark':
            n=validate_qualification(args.qualification,report,refs,prior)
            for k in ('probe','selection','numerical','tie_results','numerical_gate','numerical_sha256'): report[k]=n[k]
            report['qualification_sha256']=sha256(args.qualification)
        else:
            report['phase']='matched-shape-probe'; checkpoint()
            keys=list(map(tuple,plan['keys']))
            dynamic_probe=direct_probe=None
            try:
                dynamic_probe=PrefillGraphBank(ctx.target,cache,keys)
                direct_probe=DirectPrefillGraphBank(ctx.target,cache,keys,shared_bank=dynamic_probe)
                report['probe_memory']=dict(dynamic=dynamic_probe.memory,direct=direct_probe.memory)
                report['probe']=probe_direct(ctx,dynamic_probe,direct_probe,plan,args.seed,args.probe_trials)
                report['selection']=select_direct(report['probe'],plan)
                checkpoint()
                print('DIRECT SELECTION',json.dumps(report['selection'],indent=2),flush=True)
            finally:
                if direct_probe is not None: direct_probe.close()
                if dynamic_probe is not None: dynamic_probe.close()
                del direct_probe,dynamic_probe
                cleanup()
        if not report['selection']['keys']:
            report.update(phase='finished',complete=True,decision='blocked-no-exact-direct-shape'); return
        benchmark=args.stage!='numerical'
        memory_rows={f:{} for f in FAMILIES}
        report['standalone_memory_replays']=memory_rows
        report['bank_residency_snapshots']={}
        def one(label,v,*,numerical=False):
            if v==FROZEN:
                return run_frozen(ctx,label,cases[label],refs[label],FROZEN,None,args.cooldown_s)
            if v==SELECTIVE:
                return run_f7(ctx,label,cases[label],refs[label],SELECTIVE,short,costs,args.cooldown_s,numerical=numerical)
            return run_direct(ctx,label,cases[label],refs[label],short,combined,costs,args.cooldown_s,numerical=numerical)

        def memory_replays(v):
            # Only the active arm's graph bank(s) exist at this point.
            # Reset allocator cache before each warmup/replay. Driver
            # resets peak counters immediately before the timed replay.
            report['phase']='standalone-memory-'+v
            for f in FAMILIES:
                cleanup()
                before=snapshot(); row=one(f,v); cleanup(); after=snapshot()
                row['standalone_memory_snapshots']=dict(before=before,after=after)
                memory_rows[f][v]=row; checkpoint()
                if not exact_trial(row,refs[f]):
                    raise RuntimeError(f'Standalone memory replay is inexact: {v}/{f}')
        if benchmark:
            cleanup(); report['bank_residency_snapshots'][FROZEN]=snapshot()
            memory_replays(FROZEN)
        report['phase']='capture-short'; checkpoint()
        short=SelectivePrefillGraphBank(ctx.target,cache,list(map(tuple,report['short_selection']['keys'])))
        report['short_bank_memory']=short.memory; report['short_captures']=short.capture_rows
        if benchmark:
            cleanup(); report['bank_residency_snapshots'][SELECTIVE]=snapshot()
            memory_replays(SELECTIVE)
        report['phase']='capture-direct'; checkpoint()
        direct=DirectPrefillGraphBank(ctx.target,cache,list(map(tuple,report['selection']['keys'])),
                                        shared_bank=short)
        combined=CombinedPrefillBank(short,direct)
        report['direct_bank_memory']=direct.memory; report['direct_captures']=direct.capture_rows
        if benchmark:
            cleanup(); report['bank_residency_snapshots'][DIRECT]=snapshot()
        if args.stage!='benchmark':
            report['phase']='numerical'; rows=report['numerical']={}
            for label,requests in cases.items():
                rows[label]=one(label,DIRECT,numerical=True); checkpoint()
            ties=report['tie_results']=direct_tie_results(prior,rows,refs)
            gate=report['numerical_gate']=numerical_gate(rows,refs,ties,report['selection'])
            report['numerical_sha256']=evidence_digest(report); checkpoint()
            print('NUMERICAL GATE',json.dumps(gate,indent=2),flush=True)
            if not gate['passed'] or args.stage=='numerical':
                report.update(phase='finished',complete=True,decision='benchmark-ready' if gate['passed'] else 'blocked-numerical')
                return
        memory_replays(DIRECT)
        report['standalone_memory']=standalone_memory_summary(memory_rows,refs)
        # Keep the combined short/direct pool resident for every timed arm.
        # Use the separately measured standalone peaks for memory decisions;
        # interleaved raw peaks are retained as additional evidence only.
        report['phase']='discarded-warmups'; report['warmups']={}
        for f in FAMILIES:
            report['warmups'][f]={}
            for v in MEMORY_VARIANTS:
                row=one(f,v); report['warmups'][f][v]=row; checkpoint()
                if not exact_trial(row,refs[f]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup'); return
        report['phase']='benchmark'; rounds=report['rounds']={f:[] for f in FAMILIES}
        rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES); rng.shuffle(families)
            for f in families:
                order=order_for_round(i); print('BENCHMARK',f,i+1,order,flush=True)
                arms={a:one(f,DIRECT if a in (DIRECT_A,DIRECT_B) else a) for a in order}
                rounds[f].append(dict(order=order,arms=arms)); checkpoint()
        summary=benchmark_summary(rounds,refs,report['standalone_memory'],
                                  report['numerical_gate']['passed'],report['selection'])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:
        if direct is not None: direct.close()
        if short is not None: short.close()
        cleanup()


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    p.add_argument('--f5s',type=Path); p.add_argument('--f6',type=Path); p.add_argument('--f7',type=Path)
    p.add_argument('--qualification',type=Path); p.add_argument('--out',type=Path,required=True)
    # load_pinned() requires args.canary; use the same pinned fixture
    # defaults and path checks as the historical F.7 runner.
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8); p.add_argument('--probe-trials',type=int,default=6)
    p.add_argument('--cooldown-s',type=float,default=1.5); p.add_argument('--seed',type=int,default=80017)
    args=p.parse_args(argv)
    if args.trials<8 or args.trials%4 or args.probe_trials<3 or not 1.5<=args.cooldown_s<=10:
        p.error('Require >=8 trials in complete four-round cycles, >=3 probe triplets, cooldown 1.5-10 s')
    if (args.stage=='benchmark')!=(args.qualification is not None): p.error('--qualification required only for benchmark')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    if args.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or args.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.8 uses the pinned historical fixtures only')
    return args


def main(argv=None):
    args=parse_args(argv)
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,verify_audit=verifier_audit(),
                settings=dict(trials=args.trials,probe_trials=args.probe_trials,cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        paths,prior,previous,cases,provenance=select_history(ROOT,f5s_path=args.f5s,f6_path=args.f6,f7_path=args.f7)
        report.update(fingerprints=f8_fingerprints(args.inputs,args.canary),
                      history_sha256={v:sha256(path) for v,path in zip(('f5s','f6','f7'),paths)},
                      history_paths={v:str(path) for v,path in zip(('f5s','f6','f7'),paths)},
                      archive_probe_provenance=provenance,thread_controls=configure_threads())
        print('HISTORICAL PROOF',json.dumps(provenance),flush=True)
        run(args,report,prior,previous,cases)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally:
        write_json(args.out,report)


if __name__=='__main__': main()
