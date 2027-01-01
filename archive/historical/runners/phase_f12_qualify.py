"""F.12 full qualification, isolated graph residency and paired benchmark.

No new oracle or arithmetic. The all stage runs numerical, isolated memory
arms, and timing in fresh processes, retaining the evidence of every stage.
"""
import argparse
import gc
import json
from pathlib import Path
import random
import subprocess
import sys
import traceback
from unittest.mock import patch

from phase_e_tools import read_json,sha256,write_json
from phase_f41_tools import digest
from phase_f5s_qualify import ROOT
from phase_f6_prefill_probe import run_one as run_frozen
from phase_f8_qualify import snapshot
from phase_f9_qualify import graph_ties
import phase_f11_qualify as old
from phase_f5s_benchmark import configure_threads
from phase_f_tools import load_pinned
from src.execution.f5r_policy import FAMILIES,exact_trial
from src.execution.f5s_policy import FROZEN
from src.execution.f10_policy import numerical_gate as inherited_gate,risk_rows
from src.execution.f11_policy import memory_summary as old_memory,benchmark_summary as old_benchmark
from src.execution.f12_policy import (BASE,CANDIDATE,A,B,make_plan,probe_summary,numerical_gate,
    order_for_round,memory_summary,benchmark_summary,coverage,full_coverage)

NEW_SRC=('src/execution/f12_policy.py','src/execution/f12_graph_bank.py','src/phase_f12.py')
NEW_FILES=(*NEW_SRC,'phase_f12_probe.py','phase_f12_qualify.py')
HISTORY=(*old.HISTORY,'f11')
_old_history=old.historical_fingerprints

def historical_fingerprints(inputs,canary,root=ROOT):
    fp=_old_history(inputs,canary,root)
    files=dict(fp['historical']['prior']['source']['files'])
    for n in NEW_SRC:files.pop(n,None)
    fp['historical']['prior']['source']=dict(files=files,sha256=digest(files))
    return fp

def select_history(project=ROOT,*,f5s_path=None,f6_path=None,f7_path=None,f9_path=None,f10_path=None,f11_path=None):
    project=Path(project)
    with patch.object(old,'historical_fingerprints',historical_fingerprints):
        paths,prior,previous,n10,cases,provenance,fp=old.select_history(project,f5s_path=f5s_path,f6_path=f6_path,
            f7_path=f7_path,f9_path=f9_path,f10_path=f10_path)
    expected=dict(fingerprints=old.fingerprint(fp,project),history_sha256={k:sha256(p) for k,p in zip(HISTORY,paths)},
        environment=n10['environment'],case_sha256=digest(cases),short_selection=previous['selection'],
        base_selection=n10['selections'][n10['candidate']])
    candidates=[Path(f11_path)] if f11_path else sorted((project/'results').glob('phase_f11_all_*.json'),reverse=True)
    errors=[]
    for p in candidates:
        try:
            n=old.validate_qualification(p,expected,prior['oracle_token_ids'],prior,n10)
            if n.get('candidate')!=BASE or not n.get('summary',{}).get('complete'):
                raise ValueError('Require completed combined F.11 benchmark')
            refs=prior['oracle_token_ids'];gate=n['gates'][BASE]
            memory=old_memory(n['standalone_memory_replays'],refs,BASE)
            summary=old_benchmark(n['rounds'],refs,memory,BASE,gate)
            if memory!=n['standalone_memory'] or summary!=n['summary'] or not summary['timed_exact']:
                raise ValueError('F.11 timing/memory proof does not reproduce')
            if not gate['passed'] or not gate['fixed_stress_exact'] or not summary['target_passed'] or not summary['nonregression']:
                raise ValueError('F.11 must be numerically and performance-qualified; A/A may fail')
            n9=read_json(paths[3]) # previously hash-verified by the complete historical chain
            return (*paths,p),prior,previous,n10,n,n9,cases,provenance,expected['fingerprints']
        except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:errors.append(f'{p.name}: {exc}')
    raise ValueError(f'No compatible F.11 evidence: {errors}')

def fingerprint(fp,root=ROOT):
    return dict(historical=fp,new_sources={n:sha256(Path(root)/n) for n in NEW_FILES})

canonical=old.canonical

def evaluate(rows,refs,prior,n10,n11,plan,stress,probes):
    ties=graph_ties(prior,rows,refs)
    for t in ties:
        s=rows[t['workload']].get('stats',{});rid=t['request_id'];off=t['offset']
        t['f12_folded_offsets']=[e['offsets'][e['request_ids'].index(rid)] for e in s.get('f9_q1_events',[])
            if e.get('f11_folded') and rid in e['request_ids'] and e['offsets'][e['request_ids'].index(rid)]<=off]
        t['f12_added_prefill_exposed']=any(e['request_id']==rid and [e['old'],e['chunk'],e['final']] in plan['added_prefills']
            for e in s.get('prefill_graph_events',[]))
        t['f12_added_verify_exposed']=any(e['graph'] and e['key'] in plan['added_verify'] and rid in e['request_ids'] and
            e['offsets'][e['request_ids'].index(rid)]<=off for e in s.get('f9_verify_events',[]))
    selection={**n11['base_selection'],'verify_keys':plan['verify']}
    inherited=inherited_gate(rows,refs,ties,selection,n10['stress_labels'],n11['numerical'][BASE],
                               n10['stress_mining'],n10['stress_qualification'])
    return ties,numerical_gate(rows,refs,plan,inherited,stress,n11,probes)

FIELDS=('fingerprints','history_sha256','environment','case_sha256','plan','probe_trials','fixed_probe','probes',
        'probe_summary','numerical','ties','stress','gate','candidate','inventory')
def evidence_digest(report):
    return digest(canonical({k:report[k] for k in FIELDS}))

def validate_qualification(path,report,prior,n10,n11,n9):
    n=read_json(path)
    for k in ('fingerprints','history_sha256','environment','case_sha256','plan'):
        if n.get(k)!=report[k]:raise ValueError(f'F.12 checkpoint mismatch: {k}')
    if (not n.get('complete') or n.get('phase')!='finished' or n.get('candidate')!=CANDIDATE or
            n.get('numerical_sha256')!=evidence_digest(n)):
        raise ValueError('F.12 numerical checkpoint incomplete/modified')
    plan=make_plan(n11,n9)
    if plan!=n['plan'] or n['inventory']['graph_count']!=plan['expected_capture_count'] or n['inventory']['legacy_q1'] or n['inventory']['legacy_groups']:
        raise ValueError('Invalid compact bank proof')
    if set(n['fixed_probe'])!=set(FAMILIES) or not all(r['exact'] and all(r['checks'].values()) for r in n['fixed_probe'].values()):
        raise ValueError('Missing fixed reference trajectory')
    probe=probe_summary(plan,n['probes'],n['probe_trials'])
    if not probe['passed'] or probe!=n['probe_summary']:raise ValueError('Invalid closure probe proof')
    for f,r in n['stress'].items():
        if r.get('exact') and r['graph_risks']!=risk_rows(r['verify_events'],r['decision_trace'],graph_only=True):
            raise ValueError('Fixed stress decision trace mismatch')
    refs=prior['oracle_token_ids']
    ties,gate=evaluate(n['numerical'],refs,prior,n10,n11,plan,n['stress'],probe)
    if canonical(ties)!=n['ties'] or canonical(gate)!=n['gate'] or not gate['passed']:
        raise ValueError('F.12 numerical gate cannot be reproduced')
    return n

def load_runtime(args,report,prior):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    ctx,env=load_pinned(args)
    if env!=report['environment'] or ctx.target.config.vocab_size!=prior['vocab_size'] or ctx.max_active!=8:
        raise ValueError('Pinned runtime differs from F.11')
    cache,_=get_shared_graph_runtime(ctx.target,max_active=8,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    return ctx,cache

def cleanup():
    import torch
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()

def one(ctx,f,requests,refs,variant,runtime,costs,cooldown,*,numerical=False):
    if variant==FROZEN:return run_frozen(ctx,f,requests,refs,FROZEN,None,cooldown)
    # The actual dispatch uses unmodified F.11 arithmetic and audited metadata.
    short,bank=runtime.view(variant)
    row=old.run_variant(ctx,f,requests,refs,variant,short,bank,costs,runtime.graphs,runtime.plan['folded'],cooldown,
                        numerical=numerical)
    s=row['stats']
    if variant==CANDIDATE and s:
        checks=row['f12_checks']=dict(compact_bank=runtime.compact and not runtime.decode.q1 and not runtime.decode.groups,
            legacy_metadata_preserved=set(bank.q1)==set(runtime.plan['q1_keys']) and set(bank.groups)==set(map(tuple,runtime.plan['group_keys'])),
            physical_captures=runtime.inventory()['graph_count']==runtime.plan['expected_capture_count'],
            no_unqualified_verify=all(not e['graph'] or tuple(e['key']) in bank.verify for e in s['f9_verify_events']),
            stage_a_unchanged=s['guard_scope']=='verify' and s['guard_fallback']=='q1-serial',
            folded_route_accounting=s['f11_folded_calls']==sum(bool(e.get('f11_folded')) for e in s['f9_q1_events']))
        row['errors'].extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        row['exact']=not row['errors']
    return row

def numerical(args,report,prior,previous,n10,n11,cases):
    from src.execution.f12_graph_bank import RuntimeBank
    from phase_f12_probe import ClosureProbe,fixed_replay
    ctx,cache=load_runtime(args,report,prior);refs=prior['oracle_token_ids'];plan=report['plan']
    costs=previous['selection']['costs_ms'];checkpoint=lambda:write_json(args.out,report)
    runtime=RuntimeBank(ctx.target,cache,plan)
    try:
        report['inventory']=runtime.inventory()
        if report['inventory']['graph_count']!=plan['expected_capture_count']:raise RuntimeError('Wrong graph residency')
        report['phase']='closure-probes';fixed=report['fixed_probe']={};shadow=ClosureProbe(runtime,args.probe_trials)
        for f in FAMILIES:
            fixed[f]=fixed_replay(ctx,f,cases[f],n11['numerical'][BASE][f],refs[f],runtime,costs,shadow)
            report['probes']=shadow.evidence;checkpoint()
            if not fixed[f]['exact']:raise RuntimeError('F.11 fixed reference changed')
        proof=report['probe_summary']=probe_summary(plan,shadow.evidence,args.probe_trials);del shadow
        print('F12 CLOSURE PROBES',json.dumps(proof,indent=2),flush=True);checkpoint()
        if not proof['passed']:
            report.update(phase='finished',complete=True,candidate=None,decision='blocked-inexact-closure-probe');return
        report['phase']='numerical';rows=report['numerical']={}
        for f in cases:
            rows[f]=one(ctx,f,cases[f],refs[f],CANDIDATE,runtime,costs,args.cooldown_s,numerical=True);checkpoint()
        report['phase']='fixed-stress';stress=report['stress']={}
        for f in n10['stress_labels']:
            stress[f]=fixed_replay(ctx,f,cases[f],n10['numerical'][old.BASE][f],refs[f],runtime,costs,
                stress_reference=n11['stress'][BASE][f]);checkpoint()
        ties,gate=evaluate(rows,refs,prior,n10,n11,plan,stress,proof)
        report.update(ties=ties,gate=gate,candidate=CANDIDATE if gate['passed'] else None,
            phase='finished',complete=True,decision='benchmark-ready' if gate['passed'] else 'blocked-inexact-or-incomplete-numerical')
        report['numerical_sha256']=evidence_digest(report)
        print('F12 NUMERICAL',json.dumps({k:v for k,v in gate.items() if k!='inherited'},indent=2),flush=True)
    finally:runtime.close();cleanup()

def memory_worker(args,report,prior,previous,cases):
    """This process owns only one arm, so driver allocations cannot accumulate
    across graph banks. Measure resident deltas both before and after teardown.
    """
    from src.execution.f12_graph_bank import RuntimeBank
    ctx,cache=load_runtime(args,report,prior);refs=prior['oracle_token_ids'];runtime=None
    variant=args.memory_arm;costs=previous['selection']['costs_ms'];cleanup()
    before=snapshot()
    if variant!=FROZEN:
        runtime=RuntimeBank(ctx.target,cache,report['plan'],compact=variant==CANDIDATE)
    try:
        cleanup();after=snapshot()
        inventory=runtime.inventory() if runtime else dict(graph_count=0,compact=False)
        report.update(phase='isolated-memory',inventory=inventory,memory_arm=variant,memory_replays={},
            residency=dict(before_capture=before,after_capture=after,graph_count=inventory['graph_count']))
        for f in FAMILIES:
            cleanup();b=snapshot()
            r=one(ctx,f,cases[f],refs[f],variant,runtime,costs,args.cooldown_s)
            cleanup();a=snapshot();r['standalone_memory_snapshots']=dict(before=b,after=a)
            report['memory_replays'][f]=r;write_json(args.out,report)
            if not exact_trial(r,refs[f]):raise RuntimeError(f'Inexact isolated memory replay {variant}/{f}')
    finally:
        if runtime is not None:runtime.close()
        runtime=None;cleanup()
        if 'residency' in report:report['residency']['after_teardown']=snapshot()
    report.update(phase='finished',complete=True,decision='memory-ready')

def child_cmd(args,paths,stage,out,*,qualification=None,arm=None,invoked_all=False):
    cmd=[sys.executable,'-u',str(ROOT/'phase_f12_qualify.py'),'--stage',stage,'--out',str(out),
        '--trials',str(args.trials),'--probe-trials',str(args.probe_trials),'--cooldown-s',str(args.cooldown_s),'--seed',str(args.seed)]
    for k,p in zip(HISTORY,paths):cmd.extend(['--'+k,str(Path(p).resolve())])
    if qualification is not None:cmd.extend(['--qualification',str(Path(qualification).resolve())])
    if arm is not None:cmd.extend(['--memory-arm',arm])
    if invoked_all:cmd.append('--invoked-all')
    return cmd

def run_child(cmd):
    print('F12 SUBPROCESS',' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)

def benchmark(args,report,prior,previous,cases,paths):
    # Parent has not imported/initialized torch yet. All three memory
    # processes exit before loading the timing runtime in this process.
    memory={f:{} for f in FAMILIES};residency={};workers={}
    report.update(phase='isolated-memory',standalone_memory_replays=memory,bank_residency_snapshots=residency,memory_workers=workers)
    refs=prior['oracle_token_ids']
    for v,tag in ((FROZEN,'d43'),(BASE,'f11'),(CANDIDATE,'f12')):
        p=args.out.with_name(args.out.stem+'_memory_'+tag+'.json')
        if p.exists():raise ValueError('Refusing to overwrite isolated memory evidence')
        run_child(child_cmd(args,paths,'memory',p,qualification=args.qualification,arm=v))
        data=read_json(p)
        if not data.get('complete') or data.get('memory_arm')!=v or data.get('phase')!='finished' or (
            any(data.get(k)!=report[k] for k in ('fingerprints','history_sha256','environment','case_sha256','plan','qualification_sha256'))):
            raise ValueError('Incompatible memory worker evidence')
        if set(data['memory_replays'])!=set(FAMILIES):raise ValueError('Incomplete memory worker')
        expected_count={FROZEN:0,BASE:len(report['plan']['base_prefills'])+len(report['plan']['base_verify'])+len(report['plan']['folded_graphs'])+report['plan']['legacy_capture_count'],CANDIDATE:report['plan']['expected_capture_count']}[v]
        if data['inventory']['graph_count']!=expected_count or data['residency']['graph_count']!=expected_count:
            raise ValueError('Isolated memory worker graph inventory mismatch')
        workers[v]=dict(path=str(p),sha256=sha256(p),inventory=data['inventory'])
        residency[v]=data['residency']
        for f in FAMILIES:memory[f][v]=data['memory_replays'][f]
        write_json(args.out,report)
    report['standalone_memory']=memory_summary(memory,refs,residency)
    print('F12 ISOLATED MEMORY',json.dumps(report['standalone_memory'],indent=2),flush=True)
    # Only now initialize CUDA in the timing process.
    report['thread_controls']=configure_threads()
    from src.execution.f12_graph_bank import RuntimeBank
    ctx,cache=load_runtime(args,report,prior);costs=previous['selection']['costs_ms']
    runtime=RuntimeBank(ctx.target,cache,report['plan']);checkpoint=lambda:write_json(args.out,report)
    try:
        report['timed_inventory']=runtime.inventory()
        report['timed_f11_view']='Original F.11 dispatch in common compact bank; physical F.11 residency measured independently.'
        if report['timed_inventory']!=report['inventory']:raise RuntimeError('Timing bank differs from qualification')
        report['phase']='discarded-warmups';report['warmups']={}
        for f in FAMILIES:
            report['warmups'][f]={}
            for v in (FROZEN,BASE,CANDIDATE):
                r=one(ctx,f,cases[f],refs[f],v,runtime,costs,args.cooldown_s)
                report['warmups'][f][v]=r;checkpoint()
                if not exact_trial(r,refs[f]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup');return
        report['phase']='benchmark';rounds=report['rounds']={f:[] for f in FAMILIES};rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES);rng.shuffle(families)
            for f in families:
                order=order_for_round(i);print('F12 BENCHMARK',f,i+1,order,flush=True)
                arms={a:one(ctx,f,cases[f],refs[f],CANDIDATE if a in (A,B) else a,runtime,costs,args.cooldown_s) for a in order}
                rounds[f].append(dict(order=order,arms=arms));checkpoint()
        summary=benchmark_summary(rounds,refs,report['standalone_memory'],CANDIDATE,report['gate'])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('F12 BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:runtime.close();cleanup()

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark','memory'),default='all')
    for k in (*HISTORY,'qualification'):p.add_argument('--'+k,type=Path)
    p.add_argument('--memory-arm',choices=(FROZEN,BASE,CANDIDATE),help=argparse.SUPPRESS)
    p.add_argument('--invoked-all',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8);p.add_argument('--probe-trials',type=int,default=4)
    p.add_argument('--cooldown-s',type=float,default=1.5);p.add_argument('--seed',type=int,default=120017)
    a=p.parse_args(argv);a.out=a.out.resolve()
    if a.trials<8 or a.trials%4 or a.probe_trials<4 or a.probe_trials%2 or not 1.5<=a.cooldown_s<=10:
        p.error('Require >=8 trials divisible by 4, >=4 even probe pairs, cooldown 1.5-10s')
    if (a.stage in ('benchmark','memory'))!=(a.qualification is not None):p.error('--qualification required only for benchmark/memory')
    if (a.stage=='memory')!=(a.memory_arm is not None) or (a.invoked_all and a.stage!='benchmark'):p.error('Invalid worker arguments')
    if a.out.exists():p.error('Refusing to overwrite evidence')
    if a.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or a.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.12 uses pinned historical fixtures only')
    return a

def main(argv=None):
    args=parse_args(argv)
    report=dict(stage='all' if args.invoked_all else args.stage,phase='starting',complete=False,auto_promoted=False,
        settings=dict(trials=args.trials,probe_trials=args.probe_trials,cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        paths,prior,previous,n10,n11,n9,cases,provenance,fp=select_history(ROOT,**{k+'_path':getattr(args,k) for k in HISTORY})
        report.update(fingerprints=fingerprint(fp),history_sha256={k:sha256(p) for k,p in zip(HISTORY,paths)},
            history_paths={k:str(p) for k,p in zip(HISTORY,paths)},archive_probe_provenance=provenance,
            environment=n11['environment'],case_sha256=digest(cases),base_variant=BASE,oracle_regenerated=False,
            plan=make_plan(n11,n9),probe_trials=args.probe_trials)
        print('F12 PLAN',json.dumps(report['plan'],indent=2),flush=True)
        if args.stage=='all':
            p=args.out.with_name(args.out.stem+'_numerical.json')
            if p.exists():raise ValueError('Refusing to overwrite numerical evidence')
            run_child(child_cmd(args,paths,'numerical',p))
            n=read_json(p)
            if not n.get('candidate'):
                report=n;report.update(stage='all',numerical_path=str(p),numerical_file_sha256=sha256(p))
                write_json(args.out,report);return
            run_child(child_cmd(args,paths,'benchmark',args.out,qualification=p,invoked_all=True))
            # The child owns the final output file, including error checkpoints.
            return
        if args.stage in ('benchmark','memory'):
            n=validate_qualification(args.qualification,report,prior,n10,n11,n9)
            report['qualification_sha256']=sha256(args.qualification);report['qualification_path']=str(args.qualification)
            for k in ('probe_trials','fixed_probe','probes','probe_summary','numerical','ties','stress','gate','candidate','inventory','numerical_sha256'):
                if args.stage=='memory' and k not in ('candidate','inventory','numerical_sha256'):continue
                report[k]=n[k]
        if args.stage=='benchmark':benchmark(args,report,prior,previous,cases,paths)
        else:
            report['thread_controls']=configure_threads()
            if args.stage=='numerical':numerical(args,report,prior,previous,n10,n11,cases)
            else:memory_worker(args,report,prior,previous,cases)
    except Exception as e:
        # Preserve the detailed checkpoint written by an all-stage child.
        if args.stage!='all' or not args.out.exists():
            report.update(complete=False,error=repr(e),traceback=traceback.format_exc());write_json(args.out,report)
        raise
    if args.stage!='all':write_json(args.out,report)

if __name__=='__main__':main()
