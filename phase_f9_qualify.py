"""F.9 full T4 qualification and end-to-end benchmark (F.7 reference).

Offline capture using observed exact verification keys and fixed B=8 Q1
attention buckets. Reuse pinned oracle evidence, never regenerate it.
"""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import random
from time import sleep
import traceback

from phase_e_tools import read_json,sha256,write_json
from phase_f41_tools import digest
from phase_f5s_qualify import ROOT,make_cases,validate_numerical
from phase_f6_prefill_probe import validate_f6_qualification,tie_results,run_one as run_frozen
from phase_f6_policy import capture_plan as old_capture_plan
from phase_f7_qualify import validate_qualification as validate_f7,segment_checks,run_candidate as run_f7
from phase_f8_qualify import historical_fingerprints as prior_fingerprints,archive_f7_fingerprints,snapshot
from phase_f5_tools import replay
from phase_f5_requalify import gpu_telemetry
from phase_f5s_benchmark import HostWindow,configure_threads,host_valid
from phase_f_tools import load_pinned
from src.execution.f5r_audit import finish
from src.execution.f5r_policy import FAMILIES,exact_trial
from src.execution.f5s_policy import FROZEN,mismatch_details
from src.execution.f7_policy import SELECTIVE,candidate_plan
from src.execution.f9_policy import (AUDIT,DECODE,VERIFY,COMBINED,VARIANTS,A,B,MAX_VERIFY_GRAPHS,
    q1_key,verify_key,capture_plan,select_shapes,variants_for,numerical_gate,choose_candidate,
    order_for_round,memory_summary,benchmark_summary)

NEW_SRC=('src/execution/f9_policy.py','src/execution/bucketed_decode_graph.py',
         'src/execution/exact_verify_graph.py','src/phase_f9.py')
NEW_FILES=(*NEW_SRC,'phase_f9_probe.py','phase_f9_qualify.py')

def historical_fingerprints(inputs,canary,root=ROOT):
    fp=prior_fingerprints(inputs,canary,root)
    files=dict(fp['historical']['prior']['source']['files'])
    for n in NEW_SRC: files.pop(n,None)
    fp['historical']['prior']['source']=dict(files=files,sha256=digest(files))
    return fp

def fingerprints(inputs,canary,root=ROOT):
    return dict(historical=historical_fingerprints(inputs,canary,root),
                new_sources={n:sha256(Path(root)/n) for n in NEW_FILES})

def select_history(project=ROOT,*,f5s_path=None,f6_path=None,f7_path=None):
    """Independently verify the F.5S -> F.6 -> F.7 chain.

    F.8 did not qualify for promotion; do not require its runner or use its
    graph selection as numerical evidence. Exclude only known F.8/F.9 new
    source files from historical manifests, as in the F.8 selector.
    """
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    current=historical_fingerprints(inputs,canary,project)
    input_data,canary_data=read_json(inputs),read_json(canary)
    p5s=[Path(f5s_path)] if f5s_path else sorted((project/'results').glob('phase_f5s_numerical_*.json'),reverse=True)
    p6s=[Path(f6_path)] if f6_path else sorted((project/'results').glob('phase_f6_*.json'),reverse=True)
    p7s=[Path(f7_path)] if f7_path else sorted((project/'results').glob('phase_f7_*.json'),reverse=True)
    m5={sha256(p):p for p in p5s};m6={sha256(p):p for p in p6s}; errors=[]
    for p7 in p7s:
        try:
            n7=read_json(p7)
            if n7.get('phase')!='finished' or not n7.get('complete'): raise ValueError('Incomplete F.7 proof')
            p5=m5[n7['f5s_sha256']];p6=m6[n7['f6_sha256']]
            n5=read_json(p5); cases=make_cases(n5['vocab_size'],input_data,canary_data)
            fp7,provenance=archive_f7_fingerprints(current,n7['fingerprints'])
            fp6=fp7['historical']; env=n7['environment']
            prior,_=validate_numerical(p5,fp6['prior'],env,cases,canary_data)
            refs=prior['oracle_token_ids']
            n6=validate_f6_qualification(p6,dict(fingerprints=fp6,environment=env,
                f5s_checkpoint_sha256=sha256(p5),case_sha256=digest(cases),capture_plan=old_capture_plan(prior),
                oracle_tie_audit=prior['oracle_tie_audit']),refs)
            previous=validate_f7(p7,dict(fingerprints=fp7,environment=env,f5s_sha256=sha256(p5),
                f6_sha256=sha256(p6),case_sha256=digest(cases),candidate_plan=candidate_plan(n6['numerical'])),refs,prior)
            return (p5,p6,p7),prior,previous,cases,provenance
        except (KeyError,ValueError,TypeError,IndexError,OSError) as exc:
            errors.append(f'{p7.name}: {exc}')
    raise ValueError(f'No compatible F.7 proof: {errors}')

def candidate_checks(row,requests,short,bank,numerical,variant):
    checks=segment_checks(row,requests,short,numerical,variant)
    s=row['stats']; q=s['f9_q1_events']; v=s['f9_verify_events']
    qkeys=set(bank.q1) if bank is not None and variant in (DECODE,COMBINED) else set()
    vkeys=set(bank.verify) if bank is not None and variant in (VERIFY,COMBINED) else set()
    q_valid=lambda e:e['key']==q1_key(e['old_lengths']) and e['graph']==(e['key'] in qkeys)
    v_valid=lambda e:tuple(e['key'])==verify_key(e['slots'],e['old_lengths'],e['key'][1]) and e['graph']==(tuple(e['key']) in vkeys)
    checks.update(q1_event_count=len(q)==s['graph_decode_calls'],verify_event_count=len(v)==s['verify_calls'],
        q1_graph_count=sum(e['graph'] for e in q)==s['f9_q1_graph_calls'],
        verify_graph_count=sum(e['graph'] for e in v)==s['f9_verify_graph_calls'],
        verify_accounting=s['f9_verify_graph_calls']+s['f9_actual_eager_verify_calls']==s['verify_calls'],
        q1_routes=all(q_valid(e) for e in q),verify_routes=all(v_valid(e) for e in v),
        physical_verify_tokens=sum(e['key'][0]*e['key'][1] for e in v)==s['verify_input_tokens'],
        verify_committed_tokens=sum(sum(e['committed_lengths']) for e in v)==s['verify_committed_tokens'],
        arrival_steps=len(s['f9_arrival_steps'])==s['steps'],
        no_extra_prefill=s['f7_pair_steps']==0,stage_a_frozen=s['guard_scope']=='verify' and s['guard_fallback']=='q1-serial')
    if numerical:
        audit=row.get('audit') or {}
        checks['verify_audit_matches']=[(e['request_ids'],e['key'][1]) for e in v]==[
            (e['request_ids'],e['physical_q']) for e in audit.get('verify_batches',[])]
    return checks

def run_variant(ctx,label,requests,refs,variant,short,bank,costs,cooldown,*,numerical=False):
    import torch
    from src.phase_f9 import make_phase_f9
    from src.phase_f7 import instrument_f7
    window=HostWindow(); telemetry={}
    def before():
        torch.cuda.synchronize(); telemetry['before']=gpu_telemetry(); window.begin()
    def after():
        window.finish(completed=True); torch.cuda.synchronize(); telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f9(c,v,short=short,bank=bank,costs=costs,cold_arm=cold_arm)
    try:
        row=replay(ctx,label,requests,refs,variant,None,engine_factory=factory,selective_logits=True,
            before_timed=before,after_timed=after,factory_transform=instrument_f7 if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        errors=row['errors']
        if not host_valid(row): errors.append(dict(telemetry_invariant='host_window_complete'))
        if row['stats']:
            checks=candidate_checks(row,requests,short,bank,numerical,variant)
            row['f9_checks']=checks; errors.extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        if numerical: row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False); torch.cuda.synchronize(); sleep(cooldown)

def graph_ties(prior,rows,refs):
    ties=tie_results(prior,rows,refs)
    for t in ties:
        row=rows[t['workload']]; s=row.get('stats',{}); rid=t['request_id']; off=t['offset']
        qs=[]; vs=[]; exact_at=False
        for e in s.get('f9_q1_events',[]):
            if e['graph'] and rid in e['request_ids']:
                j=e['request_ids'].index(rid); o=e['offsets'][j]
                if o<=off: qs.append(o)
                exact_at|=o==off
        for e in s.get('f9_verify_events',[]):
            if e['graph'] and rid in e['request_ids']:
                j=e['request_ids'].index(rid); o=e['offsets'][j]; n=e['committed_lengths'][j]
                if o<=off: vs.append([o,n])
                exact_at|=o<=off<o+n
        t.update(f9_q1_exposed=bool(qs),f9_verify_exposed=bool(vs),f9_exposed=bool(qs or vs),
                 f9_graph_at_offset=bool(exact_at),q1_offsets=qs,verify_committed_ranges=vs)
    return ties

def evidence_digest(report):
    fields=('fingerprints','history_sha256','archive_probe_provenance','environment','case_sha256',
            'short_selection','audit','capture_plan','fixed_arrival_probe','probe','selection','numerical',
            'tie_results','numerical_gates','candidate')
    return digest(json.loads(json.dumps({k:report[k] for k in fields},allow_nan=False)))

def validate_qualification(path,report,refs,prior):
    n=read_json(path)
    for k in ('fingerprints','history_sha256','archive_probe_provenance','environment','case_sha256','short_selection'):
        if n.get(k)!=report[k]: raise ValueError(f'F.9 proof mismatch: {k}')
    if n.get('numerical_sha256')!=evidence_digest(n): raise ValueError('F.9 proof digest mismatch')
    if not all(exact_trial(n['audit'][f],refs[f]) for f in FAMILIES): raise ValueError('F.9 audit inexact')
    if n['capture_plan']!=capture_plan(n['audit'],n['settings']['max_verify_graphs']):
        raise ValueError('F.9 capture plan mismatch')
    if n['selection']!=select_shapes(n['capture_plan'],n['probe']): raise ValueError('F.9 selection mismatch')
    gates={}; ties={}
    for v,rows in n['numerical'].items():
        ties[v]=graph_ties(prior,rows,refs)
        gates[v]=numerical_gate(rows,refs,ties[v],v,n['selection'])
    candidate=choose_candidate(gates,n['selection'])
    if gates!=n['numerical_gates'] or ties!=n['tie_results'] or candidate!=n['candidate'] or not candidate:
        raise ValueError('F.9 proof is incomplete/inexact')
    return n

def run(args,report,prior,previous,cases):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
    from src.execution.exact_verify_graph import SharedDecodeBank
    from phase_f9_probe import ShadowProbe,replay_fixed_arrivals
    ctx,env=load_pinned(args)
    if env!=previous['environment'] or ctx.target.config.vocab_size!=prior['vocab_size']:
        raise ValueError('F.9 runtime differs from verified history')
    report.update(environment=env,case_sha256=digest(cases),short_selection=previous['selection'],oracle_regenerated=False)
    refs=prior['oracle_token_ids']; costs=report['short_selection']['costs_ms']
    checkpoint=lambda:write_json(args.out,report)
    cache,_=get_shared_graph_runtime(ctx.target,max_active=ctx.max_active,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    if ctx.max_active!=8: raise ValueError('F.9 requires eight physical slots')
    short=bank=None
    benchmark=args.stage!='numerical'; memory={f:{} for f in FAMILIES}
    report['standalone_memory_replays']=memory; report['bank_residency_snapshots']={}
    def cleanup():
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    def close_bank():
        nonlocal bank
        if bank is not None: bank.close(); bank=None
        cleanup()
    def capture_short():
        nonlocal short
        # Release the entire exploratory shared pool, not just its selected
        # graphs. Otherwise short's live pool can pin unused probe workspace.
        close_bank()
        if short is not None: short.close(); short=None; cleanup()
        short=SelectivePrefillGraphBank(ctx.target,cache,list(map(tuple,report['short_selection']['keys'])))
    def one(f,v,*,numerical=False):
        if v==FROZEN: return run_frozen(ctx,f,cases[f],refs[f],FROZEN,None,args.cooldown_s)
        if v==SELECTIVE: return run_f7(ctx,f,cases[f],refs[f],SELECTIVE,short,costs,args.cooldown_s,numerical=numerical)
        return run_variant(ctx,f,cases[f],refs[f],v,short,bank,costs,args.cooldown_s,numerical=numerical)
    def memory_replays(v):
        report['phase']='standalone-memory-'+v; cleanup()
        report['bank_residency_snapshots'][v]=snapshot()
        for f in FAMILIES:
            cleanup(); before=snapshot(); row=one(f,v); cleanup(); after=snapshot()
            row['standalone_memory_snapshots']=dict(before=before,after=after)
            memory[f][v]=row; checkpoint()
            if not exact_trial(row,refs[f]): raise RuntimeError(f'Inexact standalone memory replay {v}/{f}')
    try:
        if args.stage=='benchmark':
            n=validate_qualification(args.qualification,report,refs,prior)
            for k in ('audit','capture_plan','fixed_arrival_probe','probe','selection','numerical','tie_results',
                      'numerical_gates','candidate','numerical_sha256'): report[k]=n[k]
            report['qualification_sha256']=sha256(args.qualification)
        if benchmark: memory_replays(FROZEN)
        report['phase']='short-capture'; checkpoint()
        capture_short()
        report['short_bank_memory']=short.memory
        if benchmark: memory_replays(SELECTIVE)
        if args.stage!='benchmark':
            report['phase']='trace-audit'; audits=report['audit']={}
            for f in FAMILIES:
                audits[f]=one(f,AUDIT,numerical=True); checkpoint()
                if not exact_trial(audits[f],refs[f]): raise RuntimeError(f'Inexact F.7 audit: {f}')
            plan=report['capture_plan']=capture_plan(audits,args.max_verify_graphs)
            print('CAPTURE PLAN',json.dumps(plan,indent=2),flush=True)
            report['phase']='matched-state-probe'; checkpoint()
            bank=SharedDecodeBank(ctx.target,cache,short,plan['q1_keys'],plan['verify_keys'])
            report['probe_bank_memory']=bank.memory
            shadow=ShadowProbe(bank,args.probe_trials); fixed=report['fixed_arrival_probe']={}
            for f in FAMILIES:
                fixed[f]=replay_fixed_arrivals(ctx,f,cases[f],audits[f],refs[f],short,bank,costs,shadow)
                report['probe']=shadow.records; checkpoint()
            report['selection']=select_shapes(plan,shadow.records)
            print('F9 SHAPE SELECTION',json.dumps(report['selection'],indent=2),flush=True)
            del shadow; close_bank(); checkpoint()
            selected=report['selection']
            if not variants_for(selected):
                report.update(phase='finished',complete=True,decision='blocked-no-exact-shapes'); return
            capture_short()
            bank=SharedDecodeBank(ctx.target,cache,short,selected['q1_keys'],selected['verify_keys'])
            report['selected_bank_memory']=bank.memory
            report['phase']='numerical'; rows=report['numerical']={}; ties=report['tie_results']={}; gates=report['numerical_gates']={}
            for v in variants_for(selected):
                if v==COMBINED and not all(gates[x]['passed'] for x in (DECODE,VERIFY)): continue
                rows[v]={}
                for label in cases:
                    rows[v][label]=one(label,v,numerical=True); checkpoint()
                ties[v]=graph_ties(prior,rows[v],refs); gates[v]=numerical_gate(rows[v],refs,ties[v],v,selected)
                print('F9 NUMERICAL',v,json.dumps(gates[v],indent=2),flush=True); checkpoint()
            report['candidate']=choose_candidate(gates,selected)
            report['numerical_sha256']=evidence_digest(report); checkpoint()
            close_bank()
            if not report['candidate'] or args.stage=='numerical':
                report.update(phase='finished',complete=True,decision='benchmark-ready' if report['candidate'] else 'blocked-numerical'); return
        candidate=report['candidate']; selected=report['selection']
        q=selected['q1_keys'] if candidate in (DECODE,COMBINED) else []
        v=selected['verify_keys'] if candidate in (VERIFY,COMBINED) else []
        report['phase']='candidate-capture'; checkpoint()
        capture_short(); report['candidate_short_bank_memory']=short.memory
        bank=SharedDecodeBank(ctx.target,cache,short,q,v)
        report['candidate_bank_memory']=bank.memory; report['candidate_captures']=bank.capture_rows
        memory_replays(candidate)
        report['standalone_memory']=memory_summary(memory,refs,candidate)
        report['phase']='discarded-warmups'; report['warmups']={}
        for f in FAMILIES:
            report['warmups'][f]={}
            for v in (FROZEN,SELECTIVE,candidate):
                row=one(f,v);report['warmups'][f][v]=row; checkpoint()
                if not exact_trial(row,refs[f]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup'); return
        report['phase']='benchmark'; rounds=report['rounds']={f:[] for f in FAMILIES}; rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES);rng.shuffle(families)
            for f in families:
                order=order_for_round(i); print('F9 BENCHMARK',f,i+1,order,flush=True)
                arms={a:one(f,candidate if a in (A,B) else a) for a in order}
                rounds[f].append(dict(order=order,arms=arms)); checkpoint()
        summary=benchmark_summary(rounds,refs,report['standalone_memory'],candidate,selected,
            tie_exposure_ok=report['numerical_gates'][candidate]['tie_exposure_ok'],
            all_selected_shapes_exercised=report['numerical_gates'][candidate]['selected_shapes_exercised'])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('F9 BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:
        close_bank()
        if short is not None: short.close()
        cleanup()

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    p.add_argument('--f5s',type=Path);p.add_argument('--f6',type=Path);p.add_argument('--f7',type=Path)
    p.add_argument('--qualification',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8);p.add_argument('--probe-trials',type=int,default=4)
    p.add_argument('--max-verify-graphs',type=int,default=MAX_VERIFY_GRAPHS)
    p.add_argument('--cooldown-s',type=float,default=1.5);p.add_argument('--seed',type=int,default=90017)
    a=p.parse_args(argv)
    if a.trials<8 or a.trials%4 or a.probe_trials<4 or a.probe_trials%2 or not 1<=a.max_verify_graphs<=MAX_VERIFY_GRAPHS or not 1.5<=a.cooldown_s<=10:
        p.error('Require trial cycles of 4 (>=8), balanced probe pairs >=4, <=20 verification graphs, cooldown 1.5-10')
    if (a.stage=='benchmark')!=(a.qualification is not None): p.error('--qualification required only for benchmark')
    if a.out.exists(): p.error('Refusing to overwrite evidence')
    if a.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or a.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.9 uses pinned historical fixtures only')
    return a

def main(argv=None):
    args=parse_args(argv)
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,
        settings=dict(trials=args.trials,probe_trials=args.probe_trials,max_verify_graphs=args.max_verify_graphs,
                      cooldown_s=args.cooldown_s,seed=args.seed))
    try:
        paths,prior,previous,cases,provenance=select_history(ROOT,f5s_path=args.f5s,f6_path=args.f6,f7_path=args.f7)
        report.update(fingerprints=fingerprints(args.inputs,args.canary),
            history_sha256={v:sha256(p) for v,p in zip(('f5s','f6','f7'),paths)},
            history_paths={v:str(p) for v,p in zip(('f5s','f6','f7'),paths)},
            archive_probe_provenance=provenance,thread_controls=configure_threads(),
            base_variant=SELECTIVE,f8_direct_slot_enabled=False)
        print('HISTORICAL PROOF',json.dumps(provenance),flush=True)
        run(args,report,prior,previous,cases)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc());raise
    finally: write_json(args.out,report)

if __name__=='__main__': main()
