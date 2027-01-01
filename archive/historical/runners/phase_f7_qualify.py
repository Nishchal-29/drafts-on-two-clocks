"""F.7: select exact profitable graphs, qualify, benchmark scheduling.

Use the F.6/F.5S hash-pinned evidence; no fresh serial oracles. Capture each
bank before any timed replay. Frozen D.4.3 and F.6 remain unchanged.
"""
import argparse
from collections import Counter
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
from phase_f6_prefill_probe import (f6_fingerprints, validate_f6_qualification, tie_results,
                                    verifier_audit, run_one as run_reference)
from phase_f6_policy import GRAPH, capture_plan, shape_name
from phase_f_tools import load_pinned
from phase_f7_probe import probe_candidates
from src.execution.f5r_audit import finish
from src.execution.f5r_policy import FAMILIES, exact_trial
from src.execution.f5s_policy import FROZEN, canonical_trace_checks, mismatch_details
from src.execution.f7_policy import (SELECTIVE, BUDGETED, BUDGETED_A, BUDGETED_B, VARIANTS, ARMS,
    candidate_plan, select_shapes, numerical_gate, benchmark_summary, order_for_round, GAP_BUDGET_MS)

NEW_SRC=('src/execution/f7_policy.py','src/execution/f7_prefill_graph.py','src/phase_f7.py')
NEW_FILES=(*NEW_SRC,'phase_f7_probe.py','phase_f7_qualify.py')


def historical_fingerprints(inputs,canary,root=ROOT):
    fp=f6_fingerprints(inputs,canary,root)
    files=dict(fp['prior']['source']['files'])
    for name in NEW_SRC: files.pop(name,None)
    fp['prior']['source']=dict(files=files,sha256=digest(files))
    return fp


def select_previous(project=ROOT, *, f5s_path=None, f6_path=None):
    """Revalidate the actual F.6 proof and its original F.5S checkpoint.

    Exclude ONLY explicitly new F.7 src files from historical source hashes.
    """
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    fp=historical_fingerprints(inputs,canary,project)
    inp,can=read_json(inputs),read_json(canary)
    f6_paths=[Path(f6_path)] if f6_path else sorted((project/'results').glob('phase_f6_*.json'),reverse=True)
    f5_paths=[Path(f5s_path)] if f5s_path else sorted((project/'results').glob('phase_f5s_numerical_*.json'),reverse=True)
    errors=[]
    for p6 in f6_paths:
        try:
            n6=read_json(p6)
            for p5 in f5_paths:
                if sha256(p5)!=n6.get('f5s_checkpoint_sha256'): continue
                n5=read_json(p5); cases=make_cases(n5['vocab_size'],inp,can)
                prior,_=validate_numerical(p5,fp['prior'],n6['environment'],cases,can)
                refs=prior['oracle_token_ids']
                expected=dict(fingerprints=fp,f5s_checkpoint_sha256=sha256(p5),environment=n6['environment'],
                              case_sha256=digest(cases),capture_plan=capture_plan(prior),
                              oracle_tie_audit=prior['oracle_tie_audit'])
                validated=validate_f6_qualification(p6,expected,refs)
                return p5,p6,prior,validated,cases
            errors.append(f'{p6.name}: no matching validated F.5S proof')
        except (KeyError,ValueError,TypeError,IndexError,OSError) as exc:
            errors.append(f'{p6.name}: {exc}')
    raise ValueError(f'No compatible F.6 numerical proof: {errors}')


def f7_fingerprints(inputs,canary,root=ROOT):
    return dict(historical=historical_fingerprints(inputs,canary,root),
                new_sources={name:sha256(Path(root)/name) for name in NEW_FILES})


def segment_checks(row,requests,bank,numerical,variant):
    s=row['stats']; audit=row.get('audit',{})
    pairs=s['f7_pair_decisions']; accepted=[r for r in pairs if r['reason'].startswith('accept-')]
    checks=dict(prefill_dispatch=s['prefill_graph_calls']+s['prefill_graph_fallback_calls']==s['prefill_calls'],
                graph_event_count=len(s['prefill_graph_events'])==s['prefill_graph_calls'],
                prefix_batching=s['phase_f_options']['batched_prefix'] is True,
                prefix_copy_accounted=s['prefix_copy_operations']==2*s['prefix_copy_batches'],
                selective_logits=s['final_prefill_calls']==s['final_prefill_logit_rows']==len(requests),
                no_graph_verification=s['graph_verify_calls']==0,
                no_emit_state_leak=s['f7_emit_state_remaining']==0,
                event_counts=s['f7_event_counts_complete'],
                all_segments_accounted=s['f7_segments']==s['prefill_calls']==s['f7_first_segments']+s['f7_pair_steps'],
                pairs_accounted=len(accepted)==s['f7_pair_steps'],
                budget_mode=s['f7_budgeted']==(variant==BUDGETED),
                decision_count=len(pairs)==(s['f7_first_segments'] if variant==BUDGETED else 0),
                unique_pair_steps=len({r['step'] for r in accepted})==len(accepted),
                safe_pair_steps=all(not r['was_speculative'] and not r['rechecked'] and
                    (r['active_rows']==0 if r['reason']=='accept-idle' else
                     r['active_rows']>0 and r['predicted_gap_ms']<=GAP_BUDGET_MS) for r in accepted))
    if numerical:
        checks['audit_complete']=bool(audit.get('complete'))
        if checks['audit_complete']:
            checks.update(canonical_trace_checks(audit,requests,s))
            keys=lambda p:(p['request_id'],p['old'],p['chunk'],p['final'])
            actual=[keys(p) for p in audit['prefills']]
            used=Counter(keys(p) for p in s['prefill_graph_events'])
            expected=Counter(keys(p) for p in audit['prefills'] if bank.supports((p['old'],p['chunk'],p['final'])))
            checks['graph_events_match_actual_prefills']=used==expected
            if variant==BUDGETED:
                expected_order=[]
                for r in pairs:
                    expected_order.append(keys(r['first']))
                    if r['reason'].startswith('accept-'): expected_order.append(keys(r['second']))
                checks['actual_segment_order_matches_plan']=actual==expected_order
    return checks


def run_candidate(ctx,label,requests,refs,variant,bank,costs,cooldown,*,numerical=False):
    import torch
    from src.phase_f7 import make_phase_f7, instrument_f7
    window=HostWindow(); telemetry={}
    def before():
        torch.cuda.synchronize(); telemetry['before']=gpu_telemetry(); window.begin()
    def after():
        window.finish(completed=True); torch.cuda.synchronize(); telemetry['after']=gpu_telemetry()
        telemetry['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    def factory(c,v,*,cold_arm=None):
        return make_phase_f7(c,v,bank=bank,reference_bank=None,costs=costs,cold_arm=cold_arm)
    try:
        row=replay(ctx,label,requests,refs,variant,None,engine_factory=factory,selective_logits=True,
            before_timed=before,after_timed=after,factory_transform=instrument_f7 if numerical else None,
            audit_result=finish if numerical else None,capture_failure=True)
        row.update(gpu_telemetry=telemetry,host_timing=window.data)
        errors=row['errors']
        if not host_valid(row): errors.append(dict(telemetry_invariant='host_window_complete'))
        if row['stats']:
            checks=segment_checks(row,requests,bank,numerical,variant)
            row['f7_checks']=checks
            errors.extend(dict(telemetry_invariant=k) for k,ok in checks.items() if not ok)
        if numerical: row['mismatch_details']=mismatch_details(errors,row.get('audit') or {})
        row['exact']=not errors
        return row
    finally:
        window.finish(completed=False)
        torch.cuda.synchronize(); sleep(cooldown)


def evidence_digest(report):
    fields=('fingerprints','f5s_sha256','f6_sha256','environment','case_sha256','candidate_plan',
            'probe','selection','numerical','tie_results','numerical_gate')
    return digest(json.loads(json.dumps({k:report[k] for k in fields},allow_nan=False)))


def validate_qualification(path,report,refs,prior):
    n=read_json(path)
    for key in ('fingerprints','f5s_sha256','f6_sha256','environment','case_sha256','candidate_plan'):
        if n.get(key)!=report[key]: raise ValueError(f'F.7 proof mismatch: {key}')
    if n.get('numerical_sha256')!=evidence_digest(n): raise ValueError('F.7 evidence digest mismatch')
    if sorted(tuple(r['key']) for r in n['probe'])!=sorted(tuple(k) for k in report['candidate_plan']['keys']):
        raise ValueError('Incomplete shape probe')
    if n['selection']!=select_shapes(n['probe']) or not n['selection']['keys']:
        raise ValueError('F.7 selection mismatch')
    ties={v:tie_results(prior,n['numerical'][v],refs) for v in VARIANTS}
    gate=numerical_gate(n['numerical'],refs,ties)
    if ties!=n['tie_results'] or gate!=n['numerical_gate'] or not gate['passed']:
        raise ValueError('F.7 numerical proof did not pass')
    return n


def run(args,report,prior,previous,cases):
    import torch
    from src.cuda_graph_decoder import get_shared_graph_runtime
    from src.execution.prefill_graph import PrefillGraphBank
    from src.execution.f7_prefill_graph import SelectivePrefillGraphBank
    ctx,env=load_pinned(args)
    if env!=previous['environment'] or ctx.target.config.vocab_size!=prior['vocab_size']:
        raise ValueError('F.7 runtime differs from verified F.6')
    report.update(environment=env,case_sha256=digest(cases),oracle_regenerated=False,
                  candidate_plan=candidate_plan(previous['numerical']),f6_reference_plan=previous['capture_plan'])
    refs=prior['oracle_token_ids']
    checkpoint=lambda:write_json(args.out,report)
    cache,_=get_shared_graph_runtime(ctx.target,max_active=ctx.max_active,max_seq_len=840,
        dtype=next(ctx.target.parameters()).dtype,device=ctx.device,contiguous_fast_path=True)
    bank=ref_bank=None
    try:
        if args.stage=='benchmark':
            n=validate_qualification(args.qualification,report,refs,prior)
            for k in ('probe','selection','numerical','tie_results','numerical_gate','numerical_sha256'): report[k]=n[k]
            report['qualification_sha256']=sha256(args.qualification)
        else:
            report['phase']='candidate-shape-probe'; checkpoint()
            keys=list(map(tuple,report['candidate_plan']['keys']))
            exploratory=SelectivePrefillGraphBank(ctx.target,cache,keys)
            try:
                report['exploratory_memory']=exploratory.memory
                report['probe']=probe_candidates(ctx,exploratory,keys,args.seed,args.probe_trials)
                report['selection']=select_shapes(report['probe']); checkpoint()
                print('SHAPE SELECTION',json.dumps(report['selection'],indent=2),flush=True)
            finally:
                exploratory.close(); del exploratory; gc.collect(); torch.cuda.empty_cache()
        if not report['selection']['keys']:
            report.update(phase='finished',complete=True,decision='no-profitable-exact-shapes'); return
        keys=list(map(tuple,report['selection']['keys'])); costs=report['selection']['costs_ms']
        report['phase']='capture-selected'; checkpoint()
        bank=SelectivePrefillGraphBank(ctx.target,cache,keys)
        report['candidate_memory']=bank.memory; report['candidate_captures']=bank.capture_rows
        if args.stage!='benchmark':
            report['phase']='numerical'; rows=report['numerical']={v:{} for v in VARIANTS}
            for label,requests in cases.items():
                for v in VARIANTS:
                    rows[v][label]=run_candidate(ctx,label,requests,refs[label],v,bank,costs,args.cooldown_s,numerical=True)
                    checkpoint()
            report['tie_results']={v:tie_results(prior,rows[v],refs) for v in VARIANTS}
            gate=report['numerical_gate']=numerical_gate(rows,refs,report['tie_results'])
            report['numerical_sha256']=evidence_digest(report)
            print('NUMERICAL GATE',json.dumps(gate,indent=2),flush=True); checkpoint()
            if not gate['passed'] or args.stage=='numerical':
                report.update(phase='finished',complete=True,decision='benchmark-ready' if gate['passed'] else 'blocked-numerical'); return
        # F.6 and F.7 banks resident throughout all timed arms, so no
        # arm-dependent captures/resets or lazy allocations in the timed window.
        report['phase']='capture-reference'; checkpoint()
        ref_bank=PrefillGraphBank(ctx.target,cache,list(map(tuple,previous['capture_plan']['keys'])))
        report['reference_memory']=ref_bank.memory; report['reference_captures']=ref_bank.capture_rows
        def one(label,arm):
            if arm in (FROZEN,GRAPH):
                return run_reference(ctx,label,cases[label],refs[label],arm,ref_bank,args.cooldown_s)
            variant=BUDGETED if arm in (BUDGETED_A,BUDGETED_B) else arm
            return run_candidate(ctx,label,cases[label],refs[label],variant,bank,costs,args.cooldown_s)
        report['phase']='discarded-warmups'; report['warmups']={}
        for label in FAMILIES:
            report['warmups'][label]={}
            for arm in (FROZEN,GRAPH,SELECTIVE,BUDGETED_A):
                row=one(label,arm); report['warmups'][label][arm]=row
                if not exact_trial(row,refs[label]):
                    report.update(phase='finished',complete=True,decision='blocked-inexact-warmup'); return
            checkpoint()
        report['phase']='benchmark'; rounds=report['rounds']={f:[] for f in FAMILIES}
        rng=random.Random(args.seed)
        for i in range(args.trials):
            families=list(FAMILIES); rng.shuffle(families)
            for label in families:
                order=order_for_round(i); print('BENCHMARK',label,i+1,order,flush=True)
                arms={arm:one(label,arm) for arm in order}
                rounds[label].append(dict(order=order,arms=arms)); checkpoint()
        summary=benchmark_summary(rounds,refs,dict(reference=ref_bank.memory,candidate=bank.memory),
                                  report['numerical_gate']['passed'])
        report.update(summary=summary,decision=summary['decision'],complete=summary['complete'],phase='finished')
        print('BENCHMARK SUMMARY',json.dumps(summary,indent=2),flush=True)
    finally:
        for b in (ref_bank,bank):
            if b is not None: b.close()
        gc.collect(); torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('all','numerical','benchmark'),default='all')
    p.add_argument('--f5s',type=Path); p.add_argument('--f6',type=Path); p.add_argument('--qualification',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json')
    p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--trials',type=int,default=8); p.add_argument('--probe-trials',type=int,default=3)
    p.add_argument('--cooldown-s',type=float,default=1.5); p.add_argument('--seed',type=int,default=70017)
    args=p.parse_args()
    if args.trials<8 or args.trials%8 or args.probe_trials<3 or not 1.5<=args.cooldown_s<=10:
        p.error('Require >=8 trials in complete 8-round cycles, >=3 shape pairs, cooldown 1.5-10 s')
    if (args.stage=='benchmark')!=(args.qualification is not None): p.error('--qualification required only for benchmark')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    if args.inputs.resolve()!=(ROOT/'public-inputs.json').resolve() or args.canary.resolve()!=(ROOT/'public-oracle.json').resolve():
        p.error('F.7 uses the pinned historical fixtures only')
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,verify_audit=verifier_audit(),
                settings=dict(trials=args.trials,probe_trials=args.probe_trials,cooldown_s=args.cooldown_s,
                              seed=args.seed,gap_budget_ms=GAP_BUDGET_MS))
    try:
        p5,p6,prior,previous,cases=select_previous(ROOT,f5s_path=args.f5s,f6_path=args.f6)
        report.update(fingerprints=f7_fingerprints(args.inputs,args.canary),f5s_sha256=sha256(p5),f6_sha256=sha256(p6),
                      f5s_path=str(p5),f6_path=str(p6),thread_controls=configure_threads())
        run(args,report,prior,previous,cases)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally:
        write_json(args.out,report)


if __name__=='__main__': main()
