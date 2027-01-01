"""F.11: qualify larger prefill graphs and folded native GQA, then benchmark."""
import argparse
import gc
import json
from pathlib import Path
import random
from time import sleep
import traceback
from unittest.mock import patch
from phase_e_tools import read_json,sha256,write_json
from phase_f41_tools import digest
from phase_f5s_qualify import ROOT
from phase_f6_prefill_probe import run_one as run_frozen
from phase_f8_qualify import snapshot
import phase_f10_qualify as old
from phase_f5_tools import replay
from phase_f5_requalify import gpu_telemetry
from phase_f5s_benchmark import HostWindow,configure_threads,host_valid
from phase_f_tools import load_pinned
from src.execution.f5r_audit import finish
from src.execution.f5r_policy import FAMILIES,exact_trial
from src.execution.f5s_policy import FROZEN,mismatch_details
from src.execution.f10_policy import GROUPED,numerical_gate as inherited_gate,memory_summary as old_memory,benchmark_summary as old_benchmark
from src.execution.f11_policy import (BASE,A,B,make_plan,select,choose_candidate,numerical_gate,ordinary_route,
    order_for_round,memory_summary,benchmark_summary)

NEW_SRC=('src/execution/f11_policy.py','src/execution/extended_prefill_graph.py','src/execution/folded_gqa_graph.py','src/phase_f11.py')
NEW_FILES=(*NEW_SRC,'phase_f11_probe.py','phase_f11_qualify.py')
HISTORY=('f5s','f6','f7','f9','f10')
_old_history=old.historical_fingerprints

def historical_fingerprints(inputs,canary,root=ROOT):
    fp=_old_history(inputs,canary,root)
    files=dict(fp['historical']['prior']['source']['files'])
    for name in NEW_SRC:files.pop(name,None)
    fp['historical']['prior']['source']=dict(files=files,sha256=digest(files))
    return fp

def select_history(project=ROOT,*,f5s_path=None,f6_path=None,f7_path=None,f9_path=None,f10_path=None):
    project=Path(project)
    with patch.object(old,'historical_fingerprints',historical_fingerprints):
        paths,prior,previous,n9,cases,provenance,fp=old.select_history(project,f5s_path=f5s_path,f6_path=f6_path,
            f7_path=f7_path,f9_path=f9_path)
    expected=dict(fingerprints=old.fingerprint(fp,project),history_sha256={k:sha256(p) for k,p in zip(HISTORY,paths)},
        environment=n9['environment'],case_sha256=digest(cases),short_selection=previous['selection'],
        base_selection=n9['selection'],stress_labels=old.stress_labels(n9))
    choices=[Path(f10_path)] if f10_path else sorted((project/'results').glob('phase_f10_all_*.json'),reverse=True)
    errors=[]
    for path in choices:
        try:
            n=old.validate_qualification(path,expected,prior['oracle_token_ids'],prior,n9)
            if not n.get('complete') or n.get('phase')!='finished' or n['candidate']!=BASE:
                raise ValueError('Require completed grouped F.10 evidence')
            refs=prior['oracle_token_ids'];g=n['gates'][BASE]
            memory=old_memory(n['standalone_memory_replays'],refs,BASE)
            summary=old_benchmark(n['rounds'],refs,memory,BASE,g)
            if memory!=n['standalone_memory'] or summary!=n['summary'] or not summary['complete'] or not summary['timed_exact']:
                raise ValueError('F.10 benchmark evidence mismatch')
            if not all(g[k] for k in ('passed','all_selected_shapes_exercised','verify_tie_exposure_ok','numerical_recovery_ok','stress_qualification_ok')):
                raise ValueError('F.10 safety gate incomplete')
            return (*paths,path),prior,previous,n,cases,provenance,expected['fingerprints']
        except (ValueError,KeyError,TypeError,IndexError,OSError) as e:errors.append(f'{path.name}: {e}')
    raise ValueError(f'No compatible F.10 evidence: {errors}')

def fingerprint(fp,root=ROOT):
    return dict(historical=fp,new_sources={n:sha256(Path(root)/n) for n in NEW_FILES})

def run_variant(ctx,f,requests,refs,variant,short,bank,costs,graphs,selection,cooldown,*,numerical=False):
    import torch
    from src.phase_f11 import make_phase_f11
    from src.phase_f7 import instrument_f7
    window=HostWindow();telemetry={}
    def before():
        torch.cuda.synchronize();telemetry['before']=gpu_telemetry();window.begin()
    def after():
        window.finish(completed=True);torch.cuda.synchronize();telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f11(c,v,short=short,bank=bank,costs=costs,graphs=graphs,selection=selection,
                              cold_arm=cold_arm,trace=numerical)
    try:
        row=replay(ctx,f,requests,refs,variant,None,engine_factory=factory,selective_logits=True,
            before_timed=before,after_timed=after,factory_transform=instrument_f7 if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        errors=row['errors']
        if not host_valid(row):errors.append(dict(telemetry_invariant='host_window_complete'))
        if row['stats']:
            row['f10_checks']=old.candidate_checks(row,requests,short,bank,GROUPED,numerical)
            s=row['stats'];events=s['f9_q1_events']
            def valid(e):
                r=ordinary_route(e['old_lengths'],bank.q1,bank.groups)
                return r==e.get('f11_route') and selection.get(r)==e.get('f11_folded')
            checks=row['f11_checks']=dict(routes=all(valid(e) for e in events),
                folded_count=sum(bool(e.get('f11_folded')) for e in events)==s['f11_folded_calls'],
                optimized_count=sum(bool(e['graph'] or e.get('f11_folded')) for e in events)==s['f11_optimized_q1_calls'],
                prefill_support=all(short.supports((e['old'],e['chunk'],e['final'])) for e in s['prefill_graph_events']),
                selected_routes_only=all(not e.get('f11_folded') or e['f11_folded'] in graphs for e in events))
            errors.extend(dict(telemetry_invariant=k) for k,ok in {**row['f10_checks'],**checks}.items() if not ok)
        if numerical:row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False);torch.cuda.synchronize();sleep(cooldown)

def canonical(x):return json.loads(json.dumps(x,allow_nan=False))

def evaluate(rows,refs,prior,n10,selection,stress):
    ties=old.old.graph_ties(prior,rows,refs)
    for t in ties:
        s=rows[t['workload']].get('stats',{});rid=t['request_id'];off=t['offset']
        t['f11_folded_offsets']=[e['offsets'][e['request_ids'].index(rid)] for e in s.get('f9_q1_events',[])
            if e.get('f11_folded') and rid in e['request_ids'] and e['offsets'][e['request_ids'].index(rid)]<=off]
        t['f11_large_prefill_exposed']=any(e['request_id']==rid and [e['old'],e['chunk'],e['final']] in selection['prefills']
            for e in s.get('prefill_graph_events',[]))
    inherited=inherited_gate(rows,refs,ties,n10['selections'][BASE],n10['stress_labels'],
        n10['numerical'][BASE],n10['stress_mining'],n10['stress_qualification'])
    gate=numerical_gate(rows,refs,selection,inherited)
    from src.execution.f10_policy import risk_rows
    stress_ok=set(stress)==set(n10['stress_labels']) and all(r.get('exact') and
        r['graph_risks']==risk_rows(r['verify_events'],r['decision_trace'],graph_only=True) and
        all(x<=0 for x in r['recovery_deltas'].values()) for r in stress.values())
    gate['fixed_stress_exact']=stress_ok;gate['passed'] &= stress_ok
    return ties,gate

FIELDS=('fingerprints','history_sha256','environment','case_sha256','short_selection','base_selection','probe_trials',
        'plan','fixed_probe','probes','selection','numerical','stress','ties','gates','candidate')
def evidence_digest(report):return digest(canonical({k:report[k] for k in FIELDS}))

def validate_qualification(path,report,refs,prior,n10):
    n=read_json(path)
    for k in ('fingerprints','history_sha256','environment','case_sha256','short_selection','base_selection'):
        if n.get(k)!=report[k]:raise ValueError(f'F.11 checkpoint mismatch: {k}')
    if not n.get('complete') or n.get('phase')!='finished' or n.get('numerical_sha256')!=evidence_digest(n):
        raise ValueError('F.11 checkpoint incomplete or modified')
    plan=make_plan(n10['numerical'][BASE],set(map(tuple,n['short_selection']['keys'])),n['base_selection'])
    if set(n['fixed_probe'])!=set(FAMILIES) or not all(r['exact'] for r in n['fixed_probe'].values()):raise ValueError('Missing fixed-state proof')
    selection=select(plan,n['probes'],n['probe_trials'])
    if set(n['numerical'])!=set(n['stress']) or set(n['numerical'])!=set(selection['variants']):raise ValueError('Missing independent candidate gate')
    ties={};gates={}
    for v,rows in n['numerical'].items():ties[v],gates[v]=evaluate(rows,refs,prior,n10,selection['variants'][v],n['stress'][v])
    if (canonical(plan)!=n['plan'] or canonical(selection)!=n['selection'] or canonical(ties)!=n['ties'] or
        canonical(gates)!=n['gates'] or choose_candidate(gates,selection,plan)!=n['candidate'] or not n['candidate']):
        raise ValueError('F.11 checkpoint gates/selection do not reproduce')
    return n

def run(args,report,prior,previous,n10,cases):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
    from src.execution.extended_prefill_graph import ExtendedPrefillGraphBank,PrefillView
    from src.execution.grouped_decode_graph import ExtendedDecodeBank
    from src.execution.folded_gqa_graph import capture_folded
    from phase_f11_probe import F11Probe,fixed_replay
    ctx,env=load_pinned(args)
    if env!=n10['environment'] or ctx.target.config.vocab_size!=prior['vocab_size'] or ctx.max_active!=8:
        raise ValueError('F.11 pinned runtime differs from F.10')
    report.update(environment=env,case_sha256=digest(cases),short_selection=previous['selection'],
        base_selection=n10['selections'][BASE],oracle_regenerated=False,probe_trials=args.probe_trials)
    refs=prior['oracle_token_ids'];base=report['base_selection'];short_keys=list(map(tuple,previous['selection']['keys']))
    costs=previous['selection']['costs_ms'];checkpoint=lambda:write_json(args.out,report)
    cache,_=get_shared_graph_runtime(ctx.target,max_active=8,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    short=bank=None;graphs={};baseline_view=None;candidate_view=None;active_selection={}
    benchmark=args.stage!='numerical';memory={f:{} for f in FAMILIES}
    report['standalone_memory_replays']=memory;report['bank_residency_snapshots']={}
    def cleanup():
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    def close():
        nonlocal short,bank,graphs,baseline_view,candidate_view
        baseline_view=candidate_view=None
        for g in graphs.values():g.close()
        graphs={}
        if bank is not None:bank.close();bank=None
        if short is not None:short.close();short=None
        cleanup()
    def capture(prefills=(),folded=()):
        nonlocal short,bank,graphs,baseline_view,candidate_view
        close()
        keys=[*short_keys,*map(tuple,prefills)]
        cls=ExtendedPrefillGraphBank if prefills else SelectivePrefillGraphBank
        short=cls(ctx.target,cache,keys)
        bank=ExtendedDecodeBank(ctx.target,cache,short,base['q1_keys'],base['verify_keys'],base['group_keys'])
        graphs=capture_folded(ctx.target,cache,bank,folded) if folded else {}
        baseline_view=PrefillView(short,short_keys);candidate_view=PrefillView(short,keys)
        cleanup()
    def one(f,v,*,numerical=False):
        if v==FROZEN:return run_frozen(ctx,f,cases[f],refs[f],FROZEN,None,args.cooldown_s)
        if v==BASE:return old.run_variant(ctx,f,cases[f],refs[f],BASE,baseline_view,bank,costs,args.cooldown_s,numerical=numerical)
        return run_variant(ctx,f,cases[f],refs[f],v,candidate_view,bank,costs,graphs,active_selection,
            args.cooldown_s,numerical=numerical)
    def memory_replays(v):
        report['phase']='standalone-memory-'+v;cleanup();report['bank_residency_snapshots'][v]=snapshot()
        for f in FAMILIES:
            cleanup();before=snapshot();r=one(f,v);cleanup();after=snapshot()
            r['standalone_memory_snapshots']=dict(before=before,after=after);memory[f][v]=r;checkpoint()
            if not exact_trial(r,refs[f]):raise RuntimeError(f'Inexact memory replay {v}/{f}')
    try:
        if args.stage=='benchmark':
            n=validate_qualification(args.qualification,report,refs,prior,n10)
            for k in ('probe_trials','plan','fixed_probe','probes','selection','numerical','stress','ties','gates','candidate','numerical_sha256'):report[k]=n[k]
            report['qualification_sha256']=sha256(args.qualification)
        if benchmark:
            memory_replays(FROZEN);capture();memory_replays(BASE);close()
        if args.stage!='benchmark':
            plan=report['plan']=make_plan(n10['numerical'][BASE],set(short_keys),base)
            print('F11 CAPTURE PLAN',json.dumps(plan,indent=2),flush=True);checkpoint()
            report['phase']='matched-state-probes';capture(plan['prefills'],plan['folded_graphs'])
            report['probe_capture_memory']=dict(prefill=short.memory,decode=bank.memory,after=snapshot(),folded_count=len(graphs))
            shadow=F11Probe(bank,short,graphs,plan,args.probe_trials);fixed=report['fixed_probe']={}
            for f in FAMILIES:
                fixed[f]=fixed_replay(ctx,f,cases[f],n10['numerical'][BASE][f],refs[f],baseline_view,bank,costs,shadow)
                report['probes']=shadow.evidence;checkpoint()
            selection=report['selection']=select(plan,shadow.evidence,args.probe_trials);del shadow;close()
            print('F11 SELECTION',json.dumps(selection,indent=2),flush=True);checkpoint()
            rows=report['numerical']={};ties=report['ties']={};gates=report['gates']={};stress=report['stress']={}
            for v,s in selection['variants'].items():
                capture(s['prefills'],s['folded'].values());active_selection=s['folded']
                report['phase']='numerical-'+v;rows[v]={}
                for f in cases:
                    rows[v][f]=one(f,v,numerical=True);checkpoint()
                stress[v]={}
                for f in n10['stress_labels']:
                    stress[v][f]=fixed_replay(ctx,f,cases[f],n10['numerical'][BASE][f],refs[f],candidate_view,bank,costs,
                        graphs=graphs,selection=active_selection);cache.reset(zero_buffers=True);checkpoint()
                ties[v],gates[v]=evaluate(rows[v],refs,prior,n10,s,stress[v])
                print('F11 NUMERICAL',v,json.dumps({k:v for k,v in gates[v].items() if k!='inherited'}),flush=True)
                checkpoint();close()
            report['candidate']=choose_candidate(gates,selection,plan)
            report['numerical_sha256']=evidence_digest(report);checkpoint()
            if not report['candidate'] or not benchmark:
                report.update(phase='finished',complete=True,decision='benchmark-ready' if report['candidate'] else 'blocked-no-new-exact-candidate');return
        candidate=report['candidate'];s=report['selection']['variants'][candidate]
        capture(s['prefills'],s['folded'].values());active_selection=s['folded']
        report['candidate_bank_memory']=dict(prefill=short.memory,decode=bank.memory,folded_count=len(graphs),after=snapshot())
        report['candidate_captures']=dict(prefill=short.capture_rows,decode=bank.capture_rows,folded=sorted(graphs))
        memory_replays(candidate);report['standalone_memory']=memory_summary(memory,refs,candidate)
        report['phase']='discarded-warmups';report['warmups']={}
        for f in FAMILIES:
            report['warmups'][f]={}
            for v in (FROZEN,BASE,candidate):
                row=one(f,v);report['warmups'][f][v]=row;checkpoint()
                if not exact_trial(row,refs[f]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup');return
        report['phase']='benchmark';rounds=report['rounds']={f:[] for f in FAMILIES};rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES);rng.shuffle(families)
            for f in families:
                order=order_for_round(i);print('F11 BENCHMARK',f,i+1,order,flush=True)
                arms={a:one(f,candidate if a in (A,B) else a) for a in order}
                rounds[f].append(dict(order=order,arms=arms));checkpoint()
        summary=benchmark_summary(rounds,refs,report['standalone_memory'],candidate,report['gates'][candidate])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('F11 BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:close()

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    for key in (*HISTORY,'qualification'):p.add_argument('--'+key,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json');p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8);p.add_argument('--probe-trials',type=int,default=4)
    p.add_argument('--cooldown-s',type=float,default=1.5);p.add_argument('--seed',type=int,default=110017)
    a=p.parse_args(argv)
    if a.trials<8 or a.trials%4 or a.probe_trials<4 or a.probe_trials%2 or not 1.5<=a.cooldown_s<=10:
        p.error('Require >=8 trials divisible by 4, >=4 even probe pairs, cooldown 1.5-10s')
    if (a.stage=='benchmark')!=(a.qualification is not None):p.error('--qualification required only for benchmark')
    if a.out.exists():p.error('Refusing to overwrite evidence')
    if a.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or a.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.11 uses pinned historical fixtures only')
    return a

def main(argv=None):
    args=parse_args(argv)
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,
        settings=dict(trials=args.trials,probe_trials=args.probe_trials,cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        paths,prior,prev,n10,cases,provenance,fp=select_history(ROOT,**{k+'_path':getattr(args,k) for k in HISTORY})
        report.update(fingerprints=fingerprint(fp),history_sha256={v:sha256(p) for v,p in zip(HISTORY,paths)},
            history_paths={v:str(p) for v,p in zip(HISTORY,paths)},archive_probe_provenance=provenance,
            thread_controls=configure_threads(),base_variant=BASE)
        print('F11 HISTORY',json.dumps(report['history_paths']),flush=True)
        run(args,report,prior,prev,n10,cases)
    except Exception as e:
        report.update(complete=False,error=repr(e),traceback=traceback.format_exc());raise
    finally:write_json(args.out,report)

if __name__=='__main__':main()
