"""F.5.1/2 qualification: independent logits track, conditional cold arms.

Single pinned model runtime; no production selection or submission writes.
All candidates use the exact D.4.3 policy, original chunk caps and graph.
"""
import argparse
import gc
import json
from pathlib import Path
import random
import traceback

from phase_e_tools import TrackedFactory,read_json,write_json,sha256,validate_trial,compare_tokens
from phase_f_tools import load_pinned
from phase_f41_tools import gate_cases,oracle,digest
from phase_d_tools import telemetry_errors
from src.execution.f5_policy import (FROZEN,LOGITS,COLD,COMBINED,probe_summary,variants_for,calibration,qualification_summary)
from src.execution.f41_policy import TIE_TARGETS
from tools import mismatches


def cold_workload(inputs):
    """Keep Burst lengths/arrivals/budgets, remove shared first 16-token blocks.

    Deterministic test-only token-ID prefixes from a private fixture namespace;
    never visible to the scheduling decision as workload or request IDs.
    """
    rows=[]
    for i,r in enumerate(inputs['burst']):
        ids=list(r['prompt_ids'])
        if len(ids)<16: raise ValueError('cold fixture requires >=16 tokens')
        ids[:16]=[200+i*16+j for j in range(16)]
        rows.append(dict(r,request_id=f'cold-{i}',prompt_ids=ids))
    assert len({tuple(r['prompt_ids'][:16]) for r in rows})==len(rows)
    return rows


def replay(ctx,label,requests,expected,variant,cold_arm,*,factory_transform=None,
           before_timed=None,after_timed=None,audit_result=None,capture_failure=False,
           engine_factory=None,selective_logits=None):
    import torch
    from practice import run_replay
    from src.phase_f5 import make_phase_f5
    engine_factory=engine_factory or make_phase_f5
    if selective_logits is None: selective_logits=variant in (LOGITS,COMBINED)
    family='pressure' if label.startswith('pressure') else 'burst'
    gc.collect(); torch.cuda.synchronize()
    def factory(c):
        engine=engine_factory(c,variant,cold_arm=cold_arm)
        # The driver makes a tiny warmup engine, then a fresh replay engine.
        # Optional F.5R hooks observe only the latter, before the timed window.
        if tracked.created==1:
            if factory_transform is not None: factory_transform(engine)
            if before_timed is not None: before_timed()
        return engine
    tracked=TrackedFactory(factory)
    try:
        raw=run_replay(tracked,ctx,requests,family)
        if after_timed is not None: after_timed()
        engine=tracked.finish(); stats=engine.get_stats()
        audit=audit_result(engine,stats) if audit_result is not None else None
        del engine
        errors=mismatches(raw['token_ids'],expected)+telemetry_errors(FROZEN,stats,raw['token_ids'])
        if selective_logits:
            if (stats.get('final_prefill_calls')!=len(requests) or stats.get('final_prefill_logit_rows')!=len(requests)):
                errors.append({'telemetry_invariant':'one_lm_head_row_per_final_prefill'})
        if variant in (COLD,COMBINED):
            if stats.get('cold_changed_layers')!=stats.get('cold_changed_prefills',0)*ctx.target.config.num_hidden_layers:
                errors.append({'telemetry_invariant':'cold_layers'})
            if label=='cold-no-prefix' and (stats.get('prefix_hit_tokens')!=0 or stats.get('cold_changed_prefills')!=len(requests)):
                errors.append({'telemetry_invariant':'cold_fixture_full_exposure'})
        if label=='cold-no-prefix' and stats.get('prefix_hit_tokens')!=0:
            errors.append({'telemetry_invariant':'cold_fixture_no_prefix_hits'})
        metrics=validate_trial(raw,requests,family,f'{variant}/{label}')
        print('REPLAY',label,variant,'exact',not errors,metrics,flush=True)
        if errors: print('FIRST ERROR',errors[0],flush=True)
        return dict(exact=not errors,errors=errors,metrics=metrics,stats=stats,result=raw,
                    cold_changed_prefills=stats.get('cold_changed_prefills',0),
                    **({'audit':audit} if audit is not None else {}))
    except Exception as exc:
        # No fallback: a failed cold arm is ineligible. Release the failed
        # engine before the next factory resets shared buffers. A poisoned CUDA
        # context must still abort the run rather than produce suspect timings.
        if variant not in (COLD,COMBINED) and not capture_failure: raise RuntimeError(f'{label}/{variant}: {exc!r}') from exc
        problem=repr(exc)
        print('REPLAY FAILED',label,variant,problem,flush=True)
    tracked.latest=None
    gc.collect(); torch.cuda.synchronize()
    return dict(exact=False,errors=[{'runtime_error':problem}],metrics=None,stats={},cold_changed_prefills=0)


def run(args,report):
    import torch
    inputs,canary,prior=map(read_json,(args.inputs,args.canary,args.probe))
    if not prior.get('complete') or prior['fingerprints']['inputs_sha256']!=sha256(args.inputs) or prior['fingerprints']['canary_sha256']!=sha256(args.canary):
        raise ValueError('incomplete or incompatible F.5.0 probe')
    summary=probe_summary(prior)
    if summary!=prior['summary']: raise ValueError('F.5.0 summary does not match raw report')
    variants=list(variants_for(summary)); arm=summary['selected_cold_arm']
    report.update(variants=variants,selected_cold_arm=arm,probe_decision=summary['decision'])
    ctx,env=load_pinned(args); report['environment']=env
    if env!=prior['environment']: raise ValueError('F.5 pinned runtime mismatch')
    cases=gate_cases(inputs,ctx.target.config.vocab_size,canary); cases['cold-no-prefix']=cold_workload(inputs)
    expected={label:args.trials if label in ('burst','pressure','cold-no-prefix') else 1 for label in cases}
    report['expected_trials']=expected; report['phase']='oracle'
    refs={}; audit=[]
    def checkpoint(): write_json(args.out,report)
    for label,rows in cases.items():
        refs[label]=oracle(ctx,rows)
        print('ORACLE',label,'requests',len(rows),flush=True)
        for seed,targets in TIE_TARGETS.items():
            if label.endswith(f'-seed{seed}'):
                for rid,offset,token in targets:
                    if rid in refs[label]:
                        actual=refs[label][rid][offset]
                        audit.append(dict(seed=seed,request_id=rid,offset=offset,expected=token,actual=actual,exact=actual==token))
    compare_tokens(refs['canary'],{canary['request']['request_id']:canary['expected_token_ids']},'F.5 qualification canary')
    keys={(s,r,o,t) for s,ts in TIE_TARGETS.items() for r,o,t in ts}
    report['oracle_ties_exact']=len(audit)==len(keys) and {(r['seed'],r['request_id'],r['offset'],r['expected']) for r in audit}==keys and all(r['exact'] for r in audit)
    report['oracle_tie_audit']=audit; report['pinned_canary_exact']=True; checkpoint()
    report['phase']='discarded-warmups'; rng=random.Random(args.seed)
    labels=('burst','pressure','cold-no-prefix')
    # Full replay per public family *before* baseline A/A, not merely the
    # practice driver's tiny warmup. Reapply after all oracle work.
    for label in labels:
        report['discarded_warmups'][label]=replay(ctx,label,cases[label],refs[label],FROZEN,arm); checkpoint()
    report['phase']='calibration'
    for label in labels: report['calibration_pairs'][label]=[]
    for i in range(args.aa_pairs):
        order=list(labels); rng.shuffle(order)
        for label in order:
            # Alternate label order; both arms execute identical frozen D.4.3.
            names=('a','b') if i%2==0 else ('b','a')
            pair={n:replay(ctx,label,cases[label],refs[label],FROZEN,arm) for n in names}
            report['calibration_pairs'][label].append(pair); checkpoint()
    cal=calibration(report['calibration_pairs'],args.aa_pairs); report['calibration']=cal; report['calibration_sha256']=digest(cal)
    print('LOCKED A/A',json.dumps(cal,indent=2),flush=True); checkpoint()
    if not cal['passed']:
        report.update(phase='finished',complete=True,decision='repeat-noisy-calibration',summary=dict(complete=False,auto_promoted=False,decision='repeat-noisy-calibration'))
        return
    if not report['oracle_ties_exact']:
        report.update(phase='finished',complete=True,decision='blocked-oracle-targets',summary=dict(complete=False,auto_promoted=False,decision='blocked-oracle-targets'))
        return
    report['phase']='qualification'; checkpoint()
    # Gate all variants on the strict and tie-rich cases. Exactness failures
    # are recorded independently; logits is not conditioned on cold-arm success.
    for idx,(label,rows) in enumerate(cases.items()):
        report['workloads'][label]={v:[] for v in variants}
        for i in range(expected[label]):
            names=list(variants); rng.shuffle(names)
            for v in names:
                row=replay(ctx,label,rows,refs[label],v,arm)
                report['workloads'][label][v].append(row); checkpoint()
    assert digest(report['calibration'])==report['calibration_sha256']
    result=qualification_summary(report); report.update(summary=result,decision=result['decision'],complete=result['complete'],phase='finished')
    print('QUALIFICATION',json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe',type=Path,required=True); p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json')); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--aa-pairs',type=int,default=5); p.add_argument('--trials',type=int,default=3); p.add_argument('--seed',type=int,default=52016)
    args=p.parse_args()
    if args.aa_pairs<5 or args.trials<3: p.error('require >=5 A/A pairs and >=3 public paired trials')
    if args.out.exists(): p.error('refusing to overwrite a result')
    report=dict(phase='starting',complete=False,auto_promoted=False,pinned_canary_exact=False,discarded_warmups={},calibration_pairs={},workloads={},
                fingerprints=dict(probe_sha256=sha256(args.probe),inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary)),
                settings=dict(aa_pairs=args.aa_pairs,trials=args.trials,seed=args.seed))
    try: run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
