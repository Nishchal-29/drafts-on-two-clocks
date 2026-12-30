"""F.5S: qualify canonical cold prefill and selective logits on pinned T4.

Numerical and benchmark are separate processes. Benchmark never executes the
serial oracle; it verifies and consumes a completed numerical checkpoint.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import traceback

from phase_e_tools import read_json, sha256, write_json
from phase_f41_tools import digest, oracle
from phase_f5_tools import replay
from phase_f5_requalify import (fingerprint_sources as prior_fingerprint, evidence_digest,
    make_cases as prior_cases, oracle_audit as prior_oracle_audit, run_one as cooled_replay)
from phase_f_tools import load_pinned
from src.execution.f5r_policy import AA_PAIRS, COOLDOWN_S, FAMILIES, TRIALS, calibration, exact_trial
from src.execution.f5s_policy import (CANONICAL, CANONICAL_LOGITS, VARIANTS, HELDOUT_SEEDS, FROZEN,
    case_labels, canonical_trace_checks, mismatch_details, numerical_summary, reference_order, benchmark_summary)
from tools import fixtures

ROOT=Path(__file__).resolve().parent


def fingerprint_sources(root=ROOT):
    root=Path(root); files=prior_fingerprint(root)['files']
    for name in ('phase_f5s_probe.py','phase_f5s_qualify.py'):
        files[name]=sha256(root/name)
    return dict(files=files,sha256=digest(files))


def fingerprints(inputs,canary,root=ROOT):
    return dict(inputs_sha256=sha256(inputs),canary_sha256=sha256(canary),source=fingerprint_sources(root))


def make_cases(vocab,inputs,canary):
    # Reuse all F.5R fixtures exactly, then add both families for every seed.
    from types import SimpleNamespace
    ctx=SimpleNamespace(target=SimpleNamespace(config=SimpleNamespace(vocab_size=vocab)))
    cases=prior_cases(ctx,inputs,canary)
    for seed in HELDOUT_SEEDS:
        for family,rows in fixtures(inputs,vocab,seed).items(): cases[f'{family}-seed{seed}']=rows
    if tuple(cases)!=case_labels(): raise RuntimeError('Unexpected F.5S strict matrix')
    return cases


def oracle_audit(refs,canary):
    audit=prior_oracle_audit(refs,canary)
    actual=refs['burst-seed729']['x-194'][6]
    return [*audit,dict(seed=729,request_id='x-194',offset=6,expected=311,actual=actual,exact=actual==311)]


def heldout_label(label):
    return any(label.endswith(f'-seed{s}') for s in HELDOUT_SEEDS)


def oracle_tight_margins(ctx,rows):
    """Same serial dynamic-cache, cap=128 oracle; log tight offsets only.

    Argmax uses original logits, not topk indices; topk is observational.
    No KV clones, teacher forcing, or changes to the pinned oracle module.
    """
    import torch
    refs={}; tight=[]
    with torch.inference_mode():
        for row in rows:
            rid=row['request_id']; prompt=row['prompt_ids']; cache=None
            for start in range(0,len(prompt),128):
                ids=torch.tensor([prompt[start:start+128]],dtype=torch.long,device=ctx.device)
                out=ctx.target(input_ids=ids,past_key_values=cache,use_cache=True,return_dict=True)
                cache=out.past_key_values
            generated=[]
            for offset in range(row['output_tokens']):
                logits=out.logits[0,-1,:]; token=logits.argmax().reshape(1,1)
                ident=int(token.item()); generated.append(ident)
                values,indices=logits.topk(2); margin=float((values[0].float()-values[1].float()).item())
                if 0<=margin<=.03125:
                    tight.append(dict(request_id=rid,offset=offset,token=ident,margin=margin,
                        top2_ids=indices.tolist(),top2_logits=values.float().tolist()))
                if offset+1<row['output_tokens']:
                    out=ctx.target(input_ids=token,past_key_values=cache,use_cache=True,return_dict=True)
                    cache=out.past_key_values
            refs[rid]=generated
    return refs,tight


def replay_f5s(ctx,label,rows,refs,variant,arm,**kwargs):
    from src.phase_f5s import make_phase_f5s
    return replay(ctx,label,rows,refs,variant,arm,engine_factory=make_phase_f5s,
                  selective_logits=variant==CANONICAL_LOGITS,**kwargs)


def run_one(ctx,label,rows,refs,variant,cooldown,*,numerical=False):
    row=cooled_replay(ctx,label,rows,refs,variant,None,cooldown,numerical=numerical,replay_fn=replay_f5s)
    if variant in VARIANTS and row.get('stats'):
        stats=row['stats']; selective=variant==CANONICAL_LOGITS; logit_rows=stats.get('final_prefill_logit_rows')
        if (stats.get('phase_f_options',{}).get('selective_logits') is not selective or
            stats.get('final_prefill_calls')!=len(rows) or not isinstance(logit_rows,int) or
            (selective and logit_rows!=len(rows)) or
            (not selective and (logit_rows<len(rows) or stats.get('final_prefill_logits_avoided')!=0))):
            row['errors'].append(dict(telemetry_invariant='canonical_final_logits_accounting'))
    if numerical:
        audit=row.get('audit',{})
        if variant in VARIANTS and audit.get('complete'):
            checks=canonical_trace_checks(audit,rows,row['stats']); row['canonical_checks']=checks
            row['errors'].extend(dict(audit_invariant=k) for k,ok in checks.items() if not ok)
        row['mismatch_details']=mismatch_details(row['errors'],audit)
    row['exact']=not row['errors']
    return row


def numerical_stage(args,report,ctx,cases,canary,checkpoint):
    report.update(phase='oracle',variants=list(VARIANTS),oracle_token_ids={},heldout_tight_margins={})
    refs=report['oracle_token_ids']; tight=report['heldout_tight_margins']
    for label,rows in cases.items():
        if heldout_label(label): refs[label],tight[label]=oracle_tight_margins(ctx,rows)
        else: refs[label]=oracle(ctx,rows)
        print('ORACLE',label,len(rows),'tight offsets',len(tight.get(label,[])) if heldout_label(label) else 'n/a',flush=True)
        checkpoint()
    audit=oracle_audit(refs,canary)
    report.update(pinned_canary_exact=True,oracle_tie_audit=audit,oracle_ties_exact=len(audit)==20 and all(r['exact'] for r in audit),
                  oracle_sha256=digest(refs),heldout_tight_margins_sha256=digest(tight))
    if not report['oracle_ties_exact']:
        report.update(phase='finished',decision='blocked-oracle-targets',summary=numerical_summary(report)); return
    report['phase']='numerical'; checkpoint(); rng=random.Random(args.seed)
    for label,rows in cases.items():
        group=report['workloads'][label]={}; order=list(VARIANTS); rng.shuffle(order)
        for v in order:
            row=run_one(ctx,label,rows,refs[label],v,args.cooldown_s,numerical=True)
            margins={(t['request_id'],t['offset']):t for t in tight.get(label,[])}
            for failure in row['mismatch_details']:
                failure['oracle_tight_margin']=margins.get((failure['request_id'],failure.get('position_zero_based')))
            if heldout_label(label):
                hits=Counter()
                for restore in row.get('audit',{}).get('prefix_restores',[]): hits[restore['request_id']]+=restore['tokens']
                row['heldout_tie_exposure']=[dict(t,prefix_hit_tokens=hits[t['request_id']]) for t in tight[label]] if row.get('audit',{}).get('complete') else None
            if row['mismatch_details']: print('MISMATCH PROVENANCE',label,v,row['mismatch_details'],flush=True)
            group[v]=row; checkpoint()
    summary=numerical_summary(report)
    report.update(phase='finished',summary=summary,complete=summary['complete'],decision=summary['decision'],
                  numerical_evidence_sha256=evidence_digest(report['workloads'],refs,summary))
    print('NUMERICAL DECISION',json.dumps(summary,indent=2),flush=True)


def validate_numerical(path,expected_fingerprints,environment,cases,canary):
    n=read_json(path)
    if not (n.get('stage')=='numerical' and n.get('phase')=='finished' and n.get('complete') and
            n.get('fingerprints')==expected_fingerprints and n.get('environment')==environment and
            n.get('case_sha256')==digest(cases) and n.get('variants')==list(VARIANTS)):
        raise ValueError('F.5S checkpoint incomplete or source/fixtures/runtime changed')
    refs=n['oracle_token_ids']
    if set(refs)!=set(cases) or n.get('oracle_sha256')!=digest(refs): raise ValueError('Oracle digest mismatch')
    for label,rows in cases.items():
        if set(refs[label])!={r['request_id'] for r in rows} or any(
            len(refs[label][r['request_id']])!=r['output_tokens'] or
            any(type(t) is not int or t<0 for t in refs[label][r['request_id']]) for r in rows):
            raise ValueError(f'Incomplete/invalid oracle {label}')
    audit=oracle_audit(refs,canary)
    if audit!=n.get('oracle_tie_audit') or not all(r['exact'] for r in audit): raise ValueError('Oracle target mismatch')
    tight=n['heldout_tight_margins']
    if set(tight)!={label for label in cases if heldout_label(label)} or n.get('heldout_tight_margins_sha256')!=digest(tight):
        raise ValueError('Held-out margin evidence mismatch')
    for label,targets in tight.items():
        for t in targets:
            if not 0<=t['margin']<=.03125 or not 0<=t['offset']<len(refs[label][t['request_id']]) or refs[label][t['request_id']][t['offset']]!=t['token']:
                raise ValueError('Invalid held-out oracle margin target')
    summary=numerical_summary(n)
    if summary!=n.get('summary') or n.get('numerical_evidence_sha256')!=evidence_digest(n['workloads'],refs,summary):
        raise ValueError('Numerical raw evidence/summary digest mismatch')
    if summary['benchmark_variants']!=list(VARIANTS): raise ValueError(f'Numerical promotion blocked: {summary["decision"]}')
    return n,summary


def select_numerical(project=ROOT):
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    fp=fingerprints(inputs,canary,project); inp,can=read_json(inputs),read_json(canary)
    for path in sorted((project/'results').glob('phase_f5s_numerical_*.json'),reverse=True):
        try:
            n=read_json(path); cases=make_cases(n['vocab_size'],inp,can)
            validate_numerical(path,fp,n['environment'],cases,can); return path
        except (ValueError,KeyError,TypeError,OSError,IndexError): continue
    raise ValueError('No compatible exact F.5S checkpoint. Run/review numerical first.')


def benchmark_stage(args,report,ctx,cases,canary,checkpoint):
    n,summary=validate_numerical(args.numerical,report['fingerprints'],report['environment'],cases,canary)
    refs=n['oracle_token_ids']
    # CPU-only checkpoint validation above includes the pinned canary. NO
    # fresh serial oracle calls, even for canary, in this timing process.
    report.update(numerical_sha256=sha256(args.numerical),numerical_evidence_sha256=n['numerical_evidence_sha256'],
                  oracle_sha256=n['oracle_sha256'],numerical_summary=summary,variants=list(VARIANTS),
                  historical_reference=FROZEN,oracle_regenerated=False,phase='discarded-warmups')
    checkpoint()
    for f in FAMILIES:
        row=run_one(ctx,f,cases[f],refs[f],CANONICAL,args.cooldown_s)
        report['discarded_warmups'][f]=row; checkpoint()
        if not exact_trial(row,refs[f]):
            report.update(phase='finished',complete=True,decision='blocked-warmup-inexact'); return
    rng=random.Random(args.seed); report['phase']='calibration'; pairs=report['calibration_pairs']={f:[] for f in FAMILIES}
    for i in range(args.aa_pairs):
        families=list(FAMILIES); rng.shuffle(families); order=['a','b'] if i%2==0 else ['b','a']
        for f in families:
            pair=dict(order=order)
            for name in order:
                row=run_one(ctx,f,cases[f],refs[f],CANONICAL,args.cooldown_s)
                # Recheck actual token arrays, never trust an exact flag alone.
                row['exact']=exact_trial(row,refs[f]); pair[name]=row
            pairs[f].append(pair); checkpoint()
    cal=calibration(pairs,args.aa_pairs); report.update(calibration=cal,calibration_sha256=digest(cal)); checkpoint()
    print('LOCKED CALIBRATION',json.dumps(cal,indent=2),flush=True)
    if not cal['passed']:
        report.update(phase='finished',complete=True,decision='repeat-noisy-calibration',
                      summary=dict(complete=False,auto_promoted=False,decision='repeat-noisy-calibration')); return
    report['phase']='benchmark'; report['orders']={f:[] for f in FAMILIES}
    groups=report['workloads']={f:{v:[] for v in (*VARIANTS,FROZEN)} for f in FAMILIES}
    for i in range(args.trials):
        families=list(FAMILIES); rng.shuffle(families); order=reference_order(i)
        for f in families:
            report['orders'][f].append(order)
            for v in order:
                groups[f][v].append(run_one(ctx,f,cases[f],refs[f],v,args.cooldown_s)); checkpoint()
    if digest(report['calibration'])!=report['calibration_sha256']: raise RuntimeError('Calibration changed during benchmark')
    result=benchmark_summary(report,summary,refs)
    report.update(phase='finished',summary=result,complete=result['complete'],decision=result['decision'])
    print('BENCHMARK DECISION',json.dumps(result,indent=2),flush=True)


def run(args,report):
    inputs,canary=read_json(args.inputs),read_json(args.canary); ctx,env=load_pinned(args)
    vocab=ctx.target.config.vocab_size; cases=make_cases(vocab,inputs,canary)
    report.update(environment=env,vocab_size=vocab,case_sha256=digest(cases),heldout_seeds=list(HELDOUT_SEEDS))
    def checkpoint(): write_json(args.out,report)
    if args.stage=='numerical': numerical_stage(args,report,ctx,cases,canary,checkpoint)
    else: benchmark_stage(args,report,ctx,cases,canary,checkpoint)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('numerical','benchmark'),required=True); p.add_argument('--numerical',type=Path)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json'); p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--aa-pairs',type=int,default=AA_PAIRS)
    p.add_argument('--trials',type=int,default=TRIALS); p.add_argument('--cooldown-s',type=float,default=COOLDOWN_S)
    p.add_argument('--seed',type=int,default=55016); args=p.parse_args()
    if (args.stage=='benchmark')!=(args.numerical is not None): p.error('--numerical required only for benchmark')
    if args.aa_pairs<8 or args.aa_pairs%2 or args.trials<8 or args.trials%4 or not 1.5<=args.cooldown_s<=10:
        p.error('Require >=8 even A/A pairs, >=8 trials in complete 4-round cycles, cooldown 1.5-10 s')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,workloads={},calibration_pairs={},discarded_warmups={},
        fingerprints=fingerprints(args.inputs,args.canary),settings=dict(seed=args.seed,aa_pairs=args.aa_pairs,trials=args.trials,cooldown_s=args.cooldown_s))
    try: run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
