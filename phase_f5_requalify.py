"""F.5R: independently checkpoint numerical qualification, then benchmark.

Use the same pinned T4/model, inputs and source tree in both stages. A cold
SDPA family NO-GO never starts recovery or changes production dispatch.
"""
import argparse
import csv
from datetime import datetime,timezone
import json
from math import isfinite
from pathlib import Path
import random
import subprocess
import time
import traceback

from phase_e_tools import read_json,write_json,sha256,compare_tokens
from phase_f41_tools import gate_cases,oracle,digest
from phase_f5_tools import cold_workload,replay
from phase_f_tools import load_pinned
from src.execution.f41_policy import TIE_TARGETS
from src.execution.f5_policy import FROZEN,LOGITS,COLD,COMBINED,probe_summary,variants_for
from src.execution.f5r_policy import (FAMILIES,AA_PAIRS,TRIALS,COOLDOWN_S,case_labels,
    numerical_summary,balanced_orders,calibration,benchmark_summary)
from src.execution.f5r_audit import instrument,finish

ROOT=Path(__file__).resolve().parent
GPU_FIELDS=('index','uuid','name','clocks.current.sm','clocks.current.memory','temperature.gpu',
            'power.draw','utilization.gpu','memory.free')


def fingerprint_sources(root=ROOT):
    """Bind both sessions to actual executor, scheduling, oracle and runner code."""
    root=Path(root)
    files=[*root.joinpath('src').rglob('*.py'),*(root/name for name in (
        'phase_f5_requalify.py','phase_f5_tools.py','phase_f41_tools.py','phase_f_tools.py','phase_e_tools.py',
        'phase_d_tools.py','tools.py','metrics.py','practice.py','tests/oracle.py','benchmark/requirements-t4.txt',
        'benchmark/requirements.txt'))]
    mapping={p.relative_to(root).as_posix():sha256(p) for p in sorted(files)}
    return dict(files=mapping,sha256=digest(mapping))


def evidence_digest(workloads,refs,summary):
    # Histograms have integer keys in memory and string keys after JSON
    # round-trip. Hash the serialized representation, not Python key ordering.
    canonical=json.loads(json.dumps(dict(workloads=workloads,oracle_token_ids=refs,summary=summary),allow_nan=False))
    return digest(canonical)


def validate_probe(path,inputs,canary):
    probe=read_json(path)
    if not probe.get('complete') or probe.get('fingerprints',{}).get('inputs_sha256')!=sha256(inputs) or probe.get('fingerprints',{}).get('canary_sha256')!=sha256(canary):
        raise ValueError('F.5.0 evidence missing or incompatible')
    derived=probe_summary(probe)
    if not derived['complete'] or derived!=probe.get('summary'): raise ValueError('F.5.0 raw evidence/summary mismatch')
    return probe,derived


def select_probe(project=ROOT):
    project=Path(project)
    for path in sorted((project/'results').glob('phase_f5_probe_*.json'),reverse=True):
        try: validate_probe(path,project/'public-inputs.json',project/'public-oracle.json')
        except (ValueError,KeyError,TypeError,OSError): continue
        return path
    raise ValueError('No complete, compatible F.5.0 probe')


def select_numerical(project=ROOT):
    """Find a completed compatible checkpoint and its exact probe on disk."""
    project=Path(project); inputs=project/'public-inputs.json'; canary=project/'public-oracle.json'
    source=fingerprint_sources(project)
    for path in sorted((project/'results').glob('phase_f5r_numerical_*.json'),reverse=True):
        try:
            n=read_json(path); f=n['fingerprints']; summary=numerical_summary(n)
            if not (n.get('stage')=='numerical' and n.get('phase')=='finished' and n.get('complete') and summary==n.get('summary') and
                    f.get('source')==source and f.get('inputs_sha256')==sha256(inputs) and f.get('canary_sha256')==sha256(canary) and
                    n.get('numerical_evidence_sha256')==evidence_digest(n['workloads'],n['oracle_token_ids'],summary)):
                continue
            for probe in sorted((project/'results').glob('phase_f5_probe_*.json'),reverse=True):
                if sha256(probe)==f.get('probe_sha256'):
                    validate_probe(probe,inputs,canary); return path,probe
        except (ValueError,KeyError,TypeError,OSError): continue
    raise ValueError('No compatible completed numerical checkpoint; run numerical stage first')


def gpu_telemetry():
    """Read-only snapshots outside timed replay; not an in-kernel clock trace."""
    result=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),ok=False,gpus=[])
    try:
        proc=subprocess.run(['nvidia-smi','--query-gpu='+','.join(GPU_FIELDS),'--format=csv,noheader,nounits'],
                            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=10,check=True)
        for fields in csv.reader(proc.stdout.splitlines()):
            if len(fields)!=len(GPU_FIELDS): raise ValueError(f'Unexpected nvidia-smi row: {fields!r}')
            row={}
            for key,value in zip(GPU_FIELDS,fields):
                value=value.strip()
                if key in ('uuid','name'): row[key]=value
                else:
                    try:
                        parsed=float(value); row[key]=parsed if isfinite(parsed) else None
                    except ValueError: row[key]=None
            result['gpus'].append(row)
        result['ok']=bool(result['gpus'])
        if not result['ok']: result['error']='No GPU rows returned'
    except (OSError,ValueError,subprocess.SubprocessError) as exc: result['error']=repr(exc)
    return result


def run_one(ctx,label,rows,refs,variant,arm,cooldown,*,numerical=False,replay_fn=None):
    import torch
    telemetry={}
    def before():
        torch.cuda.synchronize(); telemetry['before']=gpu_telemetry()
    def after():
        torch.cuda.synchronize(); telemetry['after']=gpu_telemetry()
    try:
        row=(replay_fn or replay)(ctx,label,rows,refs,variant,arm,factory_transform=instrument if numerical else None,
            before_timed=before,after_timed=after,audit_result=finish if numerical else None,capture_failure=True)
        if numerical:
            audit=row.get('audit',{})
            if not audit.get('complete'): row['errors'].append({'audit_invariant':'actual_replay_trace_incomplete'})
            if variant in (COLD,COMBINED) and label in ('burst','pressure'):
                donor='b0' if label=='burst' else 's0'
                # This is a fixture-specific validation, never a scheduler rule.
                if not any(donor in p['cold_roots'] and donor!=p['request_id'] for p in audit.get('prefix_restores',[])):
                    row['errors'].append({'audit_invariant':'public_cold_donor_not_restored','donor':donor})
            mismatch_ids={e['request_id'] for e in row['errors'] if 'request_id' in e}
            row['cold_prefix_recipient_failures']=[dict(request_id=rid,cold_roots=audit.get('request_cold_roots',{}).get(rid,[]))
                for rid in audit.get('cold_prefix_recipients',[]) if rid in mismatch_ids]
            row['exact']=not row['errors']
        row['gpu_telemetry']=telemetry
        return row
    finally:
        # If a failed replay did not reach its post-hook, record the diagnostic
        # if possible. A poisoned CUDA context must stop the entire run.
        torch.cuda.synchronize()
        if 'before' not in telemetry: telemetry['before']=dict(ok=False,gpus=[],error='Timed engine was not reached')
        if 'after' not in telemetry: telemetry['after']=gpu_telemetry()
        time.sleep(cooldown)


def make_cases(ctx,inputs,canary):
    cases=gate_cases(inputs,ctx.target.config.vocab_size,canary)
    cases['cold-no-prefix']=cold_workload(inputs)
    if tuple(cases)!=case_labels(): raise RuntimeError('Unexpected F.5R strict matrix')
    return cases


def oracle_audit(refs,canary):
    expected={canary['request']['request_id']:canary['expected_token_ids']}
    compare_tokens(refs['canary'],expected,'F.5R pristine canary')
    audit=[]
    for seed,targets in TIE_TARGETS.items():
        for rid,off,tok in targets:
            matches=[group[rid] for label,group in refs.items() if label.endswith(f'-seed{seed}') and rid in group]
            if len(matches)!=1 or off>=len(matches[0]): raise ValueError(f'Missing/duplicate frozen target {seed}:{rid}@{off}')
            actual=matches[0][off]; audit.append(dict(seed=seed,request_id=rid,offset=off,expected=tok,actual=actual,exact=actual==tok))
    actual=refs['pressure']['s0'][15]
    audit.append(dict(seed=None,request_id='s0',offset=15,expected=11,actual=actual,exact=actual==11))
    return audit


def numerical_stage(args,report,ctx,cases,canary,variants,arm,checkpoint):
    report.update(phase='oracle',variants=variants,expected_workloads=list(cases),oracle_token_ids={})
    refs=report['oracle_token_ids']
    for label,rows in cases.items():
        refs[label]=oracle(ctx,rows); print('ORACLE',label,len(rows),flush=True); checkpoint()
    audit=oracle_audit(refs,canary)
    report.update(pinned_canary_exact=True,oracle_tie_audit=audit,oracle_ties_exact=len(audit)==19 and all(r['exact'] for r in audit),
                  oracle_sha256=digest(refs))
    if not report['oracle_ties_exact']:
        report.update(phase='finished',decision='blocked-oracle-targets',summary=numerical_summary(report)); return
    report['phase']='numerical'; checkpoint()
    rng=random.Random(args.seed)
    for label,rows in cases.items():
        group=report['workloads'][label]={}; order=list(variants); rng.shuffle(order)
        for v in order: # complete the matrix even if an individual candidate fails
            row=run_one(ctx,label,rows,refs[label],v,arm,args.cooldown_s,numerical=True)
            group[v]=row; checkpoint()
        base=group[FROZEN].get('stats',{})
        for v,row in group.items():
            if v==FROZEN: continue
            row['recheck_delta_vs_frozen']={k:row['stats'][k]-base[k] for k in ('q1_recheck_calls','q1_recheck_rows','serial_recheck_rows','verify_calls')
                if k in base and k in row.get('stats',{})}
        checkpoint()
    summary=numerical_summary(report)
    report.update(phase='finished',summary=summary,complete=summary['complete'],decision=summary['decision'])
    report['numerical_evidence_sha256']=evidence_digest(report['workloads'],refs,summary)
    print('NUMERICAL DECISION',json.dumps(summary,indent=2),flush=True)


def validate_numerical(path,fingerprints,environment,cases,canary,variants,arm):
    n=read_json(path)
    if n.get('stage')!='numerical' or n.get('phase')!='finished' or not n.get('complete') or n.get('fingerprints')!=fingerprints or n.get('environment')!=environment:
        raise ValueError('F.5R.1 evidence incomplete or source/probe/oracle/runtime changed')
    if n.get('selected_cold_arm')!=arm or n.get('variants')!=variants or n.get('case_sha256')!=digest(cases):
        raise ValueError('F.5R.1 variant/fixture provenance mismatch')
    refs=n['oracle_token_ids']
    if set(refs)!=set(cases) or n.get('oracle_sha256')!=digest(refs): raise ValueError('Oracle reference digest mismatch')
    for label,rows in cases.items():
        if set(refs[label])!={r['request_id'] for r in rows} or any(len(refs[label][r['request_id']])!=r['output_tokens'] for r in rows):
            raise ValueError(f'Incomplete reference {label}')
    audit=oracle_audit(refs,canary)
    if audit!=n.get('oracle_tie_audit') or not all(r['exact'] for r in audit): raise ValueError('Oracle tie evidence mismatch')
    summary=numerical_summary(n)
    if summary!=n.get('summary') or n.get('numerical_evidence_sha256')!=evidence_digest(n['workloads'],refs,summary):
        raise ValueError('Numerical raw evidence/summary digest mismatch')
    return n,summary


def benchmark_stage(args,report,ctx,cases,canary,variants,arm,checkpoint):
    n,summary=validate_numerical(args.numerical,report['fingerprints'],report['environment'],cases,canary,variants,arm)
    names=summary['benchmark_variants']; refs=n['oracle_token_ids']
    report.update(numerical_sha256=sha256(args.numerical),numerical_evidence_sha256=n['numerical_evidence_sha256'],
                  numerical_summary=summary,variants=names,oracle_sha256=n['oracle_sha256'])
    if not names:
        report.update(phase='finished',complete=True,decision=summary['decision'],summary=dict(complete=False,auto_promoted=False,decision=summary['decision'])); return
    # Check the pristine pinned oracle again on the fresh runtime, but do not
    # repeat the 76 numerical replays or regenerate the entire oracle suite.
    compare_tokens(oracle(ctx,cases['canary']),refs['canary'],'F.5R fresh session canary')
    report['pinned_canary_exact']=True; report['phase']='discarded-warmups'; checkpoint()
    for family in FAMILIES:
        report['discarded_warmups'][family]=run_one(ctx,family,cases[family],refs[family],FROZEN,arm,args.cooldown_s); checkpoint()
    rng=random.Random(args.seed); report['phase']='calibration'
    report['calibration_pairs']={f:[] for f in FAMILIES}
    for i in range(args.aa_pairs):
        families=list(FAMILIES); rng.shuffle(families); order=['a','b'] if i%2==0 else ['b','a']
        for f in families:
            pair=dict(order=order)
            for name in order: pair[name]=run_one(ctx,f,cases[f],refs[f],FROZEN,arm,args.cooldown_s)
            report['calibration_pairs'][f].append(pair); checkpoint()
    cal=calibration(report['calibration_pairs'],args.aa_pairs)
    report.update(calibration=cal,calibration_sha256=digest(cal)); checkpoint()
    print('LOCKED CALIBRATION',json.dumps(cal,indent=2),flush=True)
    if not cal['passed']:
        report.update(phase='finished',complete=True,decision='repeat-noisy-calibration',summary=dict(complete=False,auto_promoted=False,decision='repeat-noisy-calibration')); return
    # A genuine balanced crossover: each variant appears once in each order
    # within each complete cycle. Adjacent replay pairing stays in the family.
    orders=balanced_orders(names,args.trials)
    report['phase']='benchmark'; report['orders']={f:[] for f in FAMILIES}
    report['workloads']={f:{v:[] for v in names} for f in FAMILIES}
    for order in orders:
        families=list(FAMILIES); rng.shuffle(families)
        for f in families:
            report['orders'][f].append(order)
            for v in order:
                report['workloads'][f][v].append(run_one(ctx,f,cases[f],refs[f],v,arm,args.cooldown_s)); checkpoint()
    if digest(report['calibration'])!=report['calibration_sha256']: raise RuntimeError('Calibration changed during benchmark')
    result=benchmark_summary(report,summary)
    report.update(phase='finished',summary=result,complete=result['complete'],decision=result['decision'])
    print('BENCHMARK DECISION',json.dumps(result,indent=2),flush=True)


def run(args,report):
    probe,screen=validate_probe(args.probe,args.inputs,args.canary)
    inputs,canary=read_json(args.inputs),read_json(args.canary)
    ctx,env=load_pinned(args)
    if env!=probe['environment']: raise ValueError('Pinned F.5.0 runtime mismatch')
    cases=make_cases(ctx,inputs,canary)
    variants=list(variants_for(screen)); arm=screen['selected_cold_arm']
    report.update(environment=env,case_sha256=digest(cases),selected_cold_arm=arm,probe_decision=screen['decision'])
    def checkpoint(): write_json(args.out,report)
    if args.stage=='numerical': numerical_stage(args,report,ctx,cases,canary,variants,arm,checkpoint)
    else: benchmark_stage(args,report,ctx,cases,canary,variants,arm,checkpoint)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('numerical','benchmark'),required=True)
    p.add_argument('--probe',type=Path,required=True); p.add_argument('--numerical',type=Path)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json'); p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--aa-pairs',type=int,default=AA_PAIRS)
    p.add_argument('--trials',type=int,default=TRIALS); p.add_argument('--cooldown-s',type=float,default=COOLDOWN_S)
    p.add_argument('--seed',type=int,default=53016); args=p.parse_args()
    if args.stage=='benchmark' and args.numerical is None: p.error('--numerical required for benchmark')
    if args.stage=='numerical' and args.numerical is not None: p.error('--numerical only for benchmark')
    if args.aa_pairs<8 or args.aa_pairs%2 or args.trials<8 or args.trials%4 or not 1.5<=args.cooldown_s<=10: p.error('Require >=8 even A/A pairs, >=8 trials in complete 4-round cycles, cooldown 1.5–10 s')
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    report=dict(stage=args.stage,phase='starting',complete=False,auto_promoted=False,pinned_canary_exact=False,
        workloads={},calibration_pairs={},discarded_warmups={},fingerprints=dict(probe_sha256=sha256(args.probe),
        inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary),source=fingerprint_sources()),
        settings=dict(seed=args.seed,aa_pairs=args.aa_pairs,trials=args.trials,cooldown_s=args.cooldown_s))
    try: run(args,report)
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
