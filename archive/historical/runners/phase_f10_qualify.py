"""F.10: extend F.9 graph coverage and qualify mixed-context Q1 attention.

One T4 notebook run; offline capture, real-state comparisons and a 96-replay
benchmark. Historical fingerprints remain immutable. No oracle regeneration.
"""
import argparse
import gc
import json
from pathlib import Path
import random
from time import sleep
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from phase_e_tools import read_json,sha256,write_json
from phase_f41_tools import digest
from phase_f5s_qualify import ROOT
from phase_f6_prefill_probe import run_one as run_frozen
from phase_f8_qualify import snapshot
import phase_f9_qualify as old
from phase_f5_tools import replay
from phase_f5_requalify import gpu_telemetry
from phase_f5s_benchmark import HostWindow,configure_threads,host_valid
from phase_f_tools import load_pinned
from src.execution.f5r_audit import finish
from src.execution.f5r_policy import FAMILIES,exact_trial
from src.execution.f5s_policy import FROZEN,mismatch_details
from src.execution.f9_policy import verify_key,COMBINED as F9
from src.execution.f10_policy import (AUDIT,COVERAGE,GROUPED,A,B,route,make_plan,
    select_coverage,select_grouped,numerical_gate,choose_candidate,order_for_round,memory_summary,benchmark_summary,risk_rows)

NEW_SRC=('src/execution/f10_policy.py','src/execution/grouped_decode_graph.py','src/phase_f10.py')
NEW_FILES=(*NEW_SRC,'phase_f10_probe.py','phase_f10_qualify.py')
_old_history=old.historical_fingerprints

def historical_fingerprints(inputs,canary,root=ROOT):
    fp=_old_history(inputs,canary,root)
    files=dict(fp['historical']['prior']['source']['files'])
    # Only the explicit, new F.10 runtime files may be excluded from old manifests.
    for name in NEW_SRC:files.pop(name,None)
    fp['historical']['prior']['source']=dict(files=files,sha256=digest(files))
    return fp

def select_history(project=ROOT,*,f5s_path=None,f6_path=None,f7_path=None,f9_path=None):
    project=Path(project)
    # Preserve all archived source hashes without editing the F.9 runner.
    with patch.object(old,'historical_fingerprints',historical_fingerprints):
        paths,prior,previous,cases,provenance=old.select_history(project,f5s_path=f5s_path,f6_path=f6_path,f7_path=f7_path)
        fp=old.fingerprints(project/'public-inputs.json',project/'public-oracle.json',project)
    history={v:sha256(p) for v,p in zip(('f5s','f6','f7'),paths)}
    expected=dict(fingerprints=fp,history_sha256=history,archive_probe_provenance=provenance,
        environment=previous['environment'],case_sha256=digest(cases),short_selection=previous['selection'])
    paths9=[Path(f9_path)] if f9_path else sorted((project/'results').glob('phase_f9_all_*.json'),reverse=True)
    errors=[]
    for p9 in paths9:
        try:
            n=old.validate_qualification(p9,expected,prior['oracle_token_ids'],prior)
            if not n.get('complete') or n.get('phase')!='finished' or n['candidate']!=F9 or not n.get('summary',{}).get('complete'):
                raise ValueError('Require completed F.9 combined benchmark, not promotion')
            # F.9 remains experimental: validate the raw timing and memory summary,
            # not a claimed promotion. All numerical rows were revalidated above.
            from src.execution.f9_policy import memory_summary as mem9,benchmark_summary as bench9
            refs=prior['oracle_token_ids']; memory=mem9(n['standalone_memory_replays'],refs,F9)
            gate=n['numerical_gates'][F9]
            summary=bench9(n['rounds'],refs,memory,F9,n['selection'],tie_exposure_ok=gate['tie_exposure_ok'],
                           all_selected_shapes_exercised=gate['selected_shapes_exercised'])
            if memory!=n['standalone_memory'] or summary!=n['summary'] or not all(summary['timed_exact'].values()):
                raise ValueError('F.9 timing evidence mismatch')
            return (*paths,p9),prior,previous,n,cases,provenance,fp
        except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:errors.append(f'{p9.name}: {exc}')
    raise ValueError(f'No compatible F.9 benchmark: {errors}')

def fingerprint(fp,root=ROOT):
    return dict(historical=fp,new_sources={n:sha256(Path(root)/n) for n in NEW_FILES})

def candidate_checks(row,requests,short,bank,variant,numerical):
    s=row['stats'];q=s['f9_q1_events'];v=s['f9_verify_events']
    checks=old.segment_checks(row,requests,short,numerical,variant)
    groups=bank.groups if variant==GROUPED else {}
    def q_valid(e):
        expected=route(e['old_lengths'],bank.q1,groups)
        actual=(e['route'][0],tuple(e['route'][1]) if e['route'][0]=='group' else e['route'][1])
        return expected==actual and e['graph']==(expected[0]!='full')
    checks.update(q1_event_count=len(q)==s['graph_decode_calls'],verify_event_count=len(v)==s['verify_calls'],
        q1_graph_count=sum(e['graph'] for e in q)==s['f9_q1_graph_calls'],
        group_count=sum(e['route'][0]=='group' for e in q)==s['f10_group_calls'],
        verify_graph_count=sum(e['graph'] for e in v)==s['f9_verify_graph_calls'],
        verify_accounting=s['f9_verify_graph_calls']+s['f9_actual_eager_verify_calls']==s['verify_calls'],
        q1_routes=all(q_valid(e) for e in q),
        verify_routes=all(tuple(e['key'])==verify_key(e['slots'],e['old_lengths'],e['key'][1]) and
                          e['graph']==(tuple(e['key']) in bank.verify) for e in v),
        physical_verify_tokens=sum(e['key'][0]*e['key'][1] for e in v)==s['verify_input_tokens'],
        verify_committed_tokens=sum(sum(e['committed_lengths']) for e in v)==s['verify_committed_tokens'],
        arrival_steps=len(s['f9_arrival_steps'])==s['steps'],no_extra_prefill=s['f7_pair_steps']==0,
        stage_a_frozen=s['guard_scope']=='verify' and s['guard_fallback']=='q1-serial')
    if numerical:
        checks['verify_audit_matches']=[(e['request_ids'],e['key'][1]) for e in v]==[
            (e['request_ids'],e['physical_q']) for e in (row.get('audit') or {}).get('verify_batches',[])]
        checks['decision_trace_present']='f10_decision_trace' in s
    return checks

def run_variant(ctx,f,requests,refs,variant,short,bank,costs,cooldown,*,numerical=False):
    import torch
    from src.phase_f10 import make_phase_f10
    from src.phase_f7 import instrument_f7
    window=HostWindow();telemetry={}
    def before():
        torch.cuda.synchronize();telemetry['before']=gpu_telemetry();window.begin()
    def after():
        window.finish(completed=True);torch.cuda.synchronize();telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f10(c,v,short=short,bank=bank,costs=costs,cold_arm=cold_arm,trace=numerical)
    try:
        row=replay(ctx,f,requests,refs,variant,None,engine_factory=factory,selective_logits=True,
            before_timed=before,after_timed=after,factory_transform=instrument_f7 if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        errors=row['errors']
        if not host_valid(row):errors.append(dict(telemetry_invariant='host_window_complete'))
        if row['stats']:
            checks=candidate_checks(row,requests,short,bank,variant,numerical);row['f10_checks']=checks
            errors.extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        if numerical:row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False);torch.cuda.synchronize();sleep(cooldown)

def stress_labels(n9):
    # Independent previously held-out cases that actually triggered Stage A.
    rows=n9['numerical'][F9]
    eligible=[f for f,r in rows.items() if f not in FAMILIES and r['stats']['q1_recheck_rows']>0]
    heldout=('10007','271828','104729')
    ordered=sorted(eligible,key=lambda f:(not f.endswith(heldout),f))
    picks=ordered[:1]
    pressure=next((f for f in ordered if f.startswith('pressure') and f not in picks),None)
    if pressure:picks.append(pressure)
    return [*picks,*[f for f in ordered if f not in picks]][:3]

def canonical(v):
    return json.loads(json.dumps(v,allow_nan=False))

def evidence_digest(report):
    keys=('fingerprints','history_sha256','environment','case_sha256','short_selection','base_selection',
        'stress_labels','stress_mining','stress_qualification','plan','fixed_coverage','fixed_group','coverage_probe','group_probe','selections','numerical','ties','gates','candidate')
    return digest(canonical({k:report[k] for k in keys}))

def validate_qualification(path,report,refs,prior,n9):
    n=read_json(path)
    for k in ('fingerprints','history_sha256','environment','case_sha256','short_selection','base_selection','stress_labels'):
        if n.get(k)!=report[k]:raise ValueError(f'F.10 checkpoint mismatch: {k}')
    if not n.get('candidate') or n.get('numerical_sha256')!=evidence_digest(n):
        raise ValueError('F.10 checkpoint missing verified candidate/digest')
    mine={f:risk_rows(r['verify_events'],r['decision_trace']) for f,r in n['stress_mining'].items()}
    if any(mine[f]!=r['risks'] for f,r in n['stress_mining'].items()):raise ValueError('Stress decision trace mismatch')
    if set(mine)!=set(n['stress_labels']) or set(n['stress_qualification'])!=set(mine) or not all(r['exact'] for r in n['stress_mining'].values()):
        raise ValueError('Incomplete verification-specific stress mining')
    for f,r in n['stress_qualification'].items():
        if r.get('exact') and r['graph_risks']!=risk_rows(r['verify_events'],r['decision_trace'],graph_only=True):
            raise ValueError('Stress graph decision trace mismatch')
    plan=make_plan(n9['audit'],n['base_selection'],mine)
    coverage=select_coverage(plan,n['coverage_probe'],n['base_selection'])
    selections={COVERAGE:coverage}
    if plan['group_keys']:selections[GROUPED]=select_grouped(plan,n['group_probe'],coverage)
    gates={};ties={}
    for v,rows in n['numerical'].items():
        ties[v]=old.graph_ties(prior,rows,refs)
        gates[v]=numerical_gate(rows,refs,ties[v],selections[v],n['stress_labels'],n9['numerical'][F9],n['stress_mining'],n['stress_qualification'])
    if canonical(plan)!=n['plan'] or canonical(selections)!=n['selections'] or canonical(gates)!=n['gates'] or canonical(ties)!=n['ties'] or choose_candidate(gates,selections)!=n['candidate']:
        raise ValueError('F.10 checkpoint does not reproduce selection/gates')
    return n

def run(args,report,prior,previous,n9,cases):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
    from src.execution.exact_verify_graph import SharedDecodeBank
    from src.execution.grouped_decode_graph import ExtendedDecodeBank
    from phase_f10_probe import F10Probe,fixed_replay
    ctx,env=load_pinned(args)
    if env!=n9['environment'] or ctx.target.config.vocab_size!=prior['vocab_size'] or ctx.max_active!=8:
        raise ValueError('F.10 pinned runtime differs from F.9')
    report.update(environment=env,case_sha256=digest(cases),short_selection=previous['selection'],
        base_selection=n9['selection'],stress_labels=stress_labels(n9),oracle_regenerated=False)
    refs=prior['oracle_token_ids'];costs=report['short_selection']['costs_ms'];base=report['base_selection']
    checkpoint=lambda:write_json(args.out,report)
    cache,_=get_shared_graph_runtime(ctx.target,max_active=8,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    short=bank=None;benchmark=args.stage!='numerical';memory={f:{} for f in FAMILIES}
    report['standalone_memory_replays']=memory;report['bank_residency_snapshots']={}
    def cleanup():
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    def close():
        nonlocal short,bank
        if bank is not None:bank.close();bank=None
        if short is not None:short.close();short=None
        cleanup()
    def new_short():
        nonlocal short
        close()
        short=SelectivePrefillGraphBank(ctx.target,cache,list(map(tuple,report['short_selection']['keys'])))
    def capture(selection,*,legacy=False):
        nonlocal bank
        new_short()
        if legacy:
            bank=SharedDecodeBank(ctx.target,cache,short,selection['q1_keys'],selection['verify_keys'])
        else:
            bank=ExtendedDecodeBank(ctx.target,cache,short,selection['q1_keys'],selection['verify_keys'],selection.get('group_keys',[]))
    def f9_view():
        return SimpleNamespace(q1={k:bank.q1[k] for k in base['q1_keys']},
            verify={tuple(k):bank.verify[tuple(k)] for k in base['verify_keys']})
    def one(f,v,*,numerical=False):
        if v==FROZEN:return run_frozen(ctx,f,cases[f],refs[f],FROZEN,None,args.cooldown_s)
        if v==F9:return old.run_variant(ctx,f,cases[f],refs[f],F9,short,f9_view(),costs,args.cooldown_s,numerical=numerical)
        return run_variant(ctx,f,cases[f],refs[f],v,short,bank,costs,args.cooldown_s,numerical=numerical)
    def memory_replays(v):
        report['phase']='standalone-memory-'+v;cleanup();report['bank_residency_snapshots'][v]=snapshot()
        for f in FAMILIES:
            cleanup();before=snapshot();r=one(f,v);cleanup();after=snapshot()
            r['standalone_memory_snapshots']=dict(before=before,after=after);memory[f][v]=r;checkpoint()
            if not exact_trial(r,refs[f]):raise RuntimeError(f'Inexact memory replay {v}/{f}')
    try:
        if args.stage=='benchmark':
            n=validate_qualification(args.qualification,report,refs,prior,n9)
            for k in ('stress_mining','stress_qualification','plan','fixed_coverage','fixed_group','coverage_probe','group_probe',
                      'selections','numerical','ties','gates','candidate','numerical_sha256'):
                report[k]=n[k]
            report['qualification_sha256']=sha256(args.qualification)
        if benchmark:
            memory_replays(FROZEN)
            capture(base,legacy=True);report['f9_bank_memory']=bank.memory
            memory_replays(F9);close()
        if args.stage!='benchmark':
            new_short();report['phase']='mine-verification-guard-stress';mining=report['stress_mining']={}
            for f in report['stress_labels']:
                # Existing pinned independent oracle and actual archived admission trace.
                mining[f]=fixed_replay(ctx,f,cases[f],n9['numerical'][F9][f],refs[f],short,costs);checkpoint()
            plan=report['plan']=make_plan(n9['audit'],base,{f:r['risks'] for f,r in mining.items()})
            print('F10 CAPTURE PLAN',json.dumps(plan,indent=2),flush=True);checkpoint()
            report['phase']='coverage-probe'
            capture(dict(q1_keys=sorted(set(base['q1_keys'])|set(plan['q1_keys'])),
                         verify_keys=[*base['verify_keys'],*plan['verify_keys']]))
            report['coverage_probe_bank_memory']=bank.memory
            shadow=F10Probe(bank,plan,args.probe_trials);fixed=report['fixed_coverage']={}
            for f in (*FAMILIES,*report['stress_labels']):
                archive=n9['audit'][f] if f in FAMILIES else n9['numerical'][F9][f]
                fixed[f]=fixed_replay(ctx,f,cases[f],archive,refs[f],short,costs,shadow)
                report['coverage_probe']=shadow.records;checkpoint()
            coverage=select_coverage(plan,shadow.records,base);del shadow
            # Verify actual Stage-A decisions on the three deterministic archives,
            # even if an exact risk shape missed the latency selection threshold.
            # This view never enters the production selection or timed benchmark.
            report['phase']='verification-stress-continuations';stress_proof=report['stress_qualification']={}
            safe_stress={tuple(r['key']) for r in coverage['decisions'] if r['kind']=='verify' and r['exact'] and
                         r['key'] in plan['stress_keys']}
            base_verify=set(map(tuple,base['verify_keys']))
            stress_view=SimpleNamespace(q1={k:bank.q1[k] for k in base['q1_keys']},
                verify={k:bank.verify[k] for k in base_verify|safe_stress},groups={})
            for f in report['stress_labels']:
                try:
                    stress_proof[f]=fixed_replay(ctx,f,cases[f],n9['numerical'][F9][f],refs[f],short,costs,
                                                 variant=COVERAGE,bank=stress_view)
                    stress_proof[f]['test_only_keys']=[list(k) for k in sorted(safe_stress-set(map(tuple,coverage['verify_keys'])))]
                except RuntimeError as exc:
                    # No timings from a failed stress replay; a CUDA failure
                    # must still propagate rather than be hidden by cleanup.
                    torch.cuda.synchronize();cache.reset(zero_buffers=True);cleanup()
                    stress_proof[f]=dict(exact=False,error=repr(exc))
                checkpoint()
            del stress_view
            selections=report['selections']={COVERAGE:coverage}
            report['group_probe']={};report['fixed_group']={}
            if plan['group_keys']:
                report['phase']='grouped-probe'
                capture({**coverage,'group_keys':plan['group_keys']})
                report['group_probe_bank_memory']=bank.memory
                shadow=F10Probe(bank,plan,args.probe_trials,coverage=coverage)
                for f in FAMILIES:
                    report['fixed_group'][f]=fixed_replay(ctx,f,cases[f],n9['audit'][f],refs[f],short,costs,shadow)
                    report['group_probe']=shadow.records;checkpoint()
                selections[GROUPED]=select_grouped(plan,shadow.records,coverage);del shadow
            print('F10 SELECTION',json.dumps(selections,indent=2),flush=True);checkpoint()
            rows=report['numerical']={};ties=report['ties']={};gates=report['gates']={}
            for variant,selected in selections.items():
                if variant==GROUPED and (not selected['group_keys'] or not gates[COVERAGE]['passed']):continue
                # Coverage still validates the inherited F.9 arm when only grouping qualifies.
                capture(selected);report['phase']='numerical-'+variant;rows[variant]={}
                for f in cases:
                    rows[variant][f]=one(f,variant,numerical=True);checkpoint()
                ties[variant]=old.graph_ties(prior,rows[variant],refs)
                gates[variant]=numerical_gate(rows[variant],refs,ties[variant],selected,report['stress_labels'],n9['numerical'][F9],report['stress_mining'],report['stress_qualification'])
                print('F10 NUMERICAL',variant,json.dumps(gates[variant],indent=2),flush=True);checkpoint()
            report['candidate']=choose_candidate(gates,selections)
            report['numerical_sha256']=evidence_digest(report);checkpoint();close()
            if not report['candidate'] or not benchmark:
                report.update(phase='finished',complete=True,decision='benchmark-ready' if report['candidate'] else 'blocked-no-new-exact-candidate');return
        candidate=report['candidate'];selection=report['selections'][candidate]
        capture(selection);report['candidate_bank_memory']=bank.memory;report['candidate_captures']=bank.capture_rows
        memory_replays(candidate);report['standalone_memory']=memory_summary(memory,refs,candidate)
        report['phase']='discarded-warmups';report['warmups']={}
        for f in FAMILIES:
            report['warmups'][f]={}
            for v in (FROZEN,F9,candidate):
                r=one(f,v);report['warmups'][f][v]=r;checkpoint()
                if not exact_trial(r,refs[f]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup');return
        report['phase']='benchmark';rounds=report['rounds']={f:[] for f in FAMILIES};rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES);rng.shuffle(families)
            for f in families:
                order=order_for_round(i);print('F10 BENCHMARK',f,i+1,order,flush=True)
                arms={a:one(f,candidate if a in (A,B) else a) for a in order}
                rounds[f].append(dict(order=order,arms=arms));checkpoint()
        summary=benchmark_summary(rounds,refs,report['standalone_memory'],candidate,report['gates'][candidate])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('F10 BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:close()

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    for key in ('f5s','f6','f7','f9','qualification'):p.add_argument('--'+key,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8);p.add_argument('--probe-trials',type=int,default=4)
    p.add_argument('--cooldown-s',type=float,default=1.5);p.add_argument('--seed',type=int,default=100017)
    a=p.parse_args(argv)
    if a.trials<8 or a.trials%4 or a.probe_trials<4 or a.probe_trials%2 or not 1.5<=a.cooldown_s<=10:
        p.error('Require >=8 trials divisible by 4, >=4 even probe pairs, cooldown 1.5-10s')
    if (a.stage=='benchmark')!=(a.qualification is not None):p.error('--qualification required only for benchmark')
    if a.out.exists():p.error('Refusing to overwrite evidence')
    if a.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or a.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.10 uses pinned historical fixtures only')
    return a

def main(argv=None):
    args=parse_args(argv)
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,
        settings=dict(trials=args.trials,probe_trials=args.probe_trials,cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        paths,prior,prev,n9,cases,provenance,fp=select_history(ROOT,f5s_path=args.f5s,f6_path=args.f6,f7_path=args.f7,f9_path=args.f9)
        report.update(fingerprints=fingerprint(fp),history_sha256={v:sha256(p) for v,p in zip(('f5s','f6','f7','f9'),paths)},
            history_paths={v:str(p) for v,p in zip(('f5s','f6','f7','f9'),paths)},
            archive_probe_provenance=provenance,thread_controls=configure_threads(),base_variant=F9)
        print('F10 HISTORY',json.dumps(report['history_paths']),flush=True)
        run(args,report,prior,prev,n9,cases)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc());raise
    finally:write_json(args.out,report)

if __name__=='__main__':main()

