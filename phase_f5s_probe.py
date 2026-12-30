"""F.5S.1: confirm three known tripwires using actual scheduler replay.

Only three fresh replay arms: two canonical cold cases and one original-math
prefix donor case. The historical failing arms already exist in F.5R; cold
SDPA is parked, so there is no new CUTLASS or layerwise KV probe.
"""
import argparse
import json
from pathlib import Path
import traceback

from phase_e_tools import read_json, write_json
from phase_f41_tools import digest, oracle
from phase_f_tools import load_pinned
from phase_f5s_qualify import make_cases, fingerprints, run_one
from src.execution.f5s_policy import CANONICAL, FROZEN

ROOT=Path(__file__).resolve().parent
TARGETS=(('burst-seed314159',CANONICAL,'x-83',1,220,[128,1],0),
         ('pressure-seed314159',CANONICAL,'y-37',0,8,[128,128,1],0),
         ('burst-seed729',FROZEN,'x-194',6,311,[17],16))


def check_target(target,ref,row):
    label,v,rid,offset,token,expected_chunks,expected_hit=target
    audit=row.get('audit',{}); actual=row.get('result',{}).get('token_ids',{}).get(rid,[])
    chunks=[p for p in audit.get('prefills',[]) if p['request_id']==rid]
    restores=[p for p in audit.get('prefix_restores',[]) if p['request_id']==rid]
    hit=sum(p['tokens'] for p in restores)
    donors=sorted({d for p in restores for d in p['donors']})
    donor_ok=(v!=FROZEN or ('x-83' in donors and all(not p['cold_roots'] for p in restores)))
    checks=dict(oracle_target=offset<len(ref) and ref[offset]==token,
        full_continuation=actual==ref,chunk_schedule=[p['chunk'] for p in chunks]==expected_chunks,
        prefix_hit=hit==expected_hit,math_donor=donor_ok,trace_complete=bool(audit.get('complete')),
        no_runtime_or_audit_error=all('request_id' in e for e in row.get('errors',[])),
        canonical_invariants=v==FROZEN or bool(row.get('canonical_checks') and all(row['canonical_checks'].values())))
    return dict(workload=label,variant=v,request_id=rid,offset=offset,expected=token,
        actual=actual[offset] if offset<len(actual) else None,oracle=ref,generated=actual,
        prefill_chunks=chunks,prefix_hit_tokens=hit,prefix_donors=donors,checks=checks,passed=all(checks.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'public-inputs.json'); p.add_argument('--canary',type=Path,default=ROOT/'public-oracle.json')
    p.add_argument('--cooldown-s',type=float,default=1.5); p.add_argument('--out',type=Path,required=True); args=p.parse_args()
    if args.out.exists(): p.error('Refusing to overwrite evidence')
    if not 1.5<=args.cooldown_s<=10: p.error('Cooldown must be 1.5–10 seconds')
    report=dict(stage='probe',phase='starting',complete=False,auto_promoted=False,targets=[],workloads={},
                fingerprints=fingerprints(args.inputs,args.canary))
    try:
        inputs,canary=read_json(args.inputs),read_json(args.canary); ctx,env=load_pinned(args)
        cases=make_cases(ctx.target.config.vocab_size,inputs,canary); report['environment']=env
        report['phase']='probe'; write_json(args.out,report)
        for target in TARGETS:
            label,v,rid,*_=target; rows=cases[label]; refs=oracle(ctx,rows)
            result=run_one(ctx,label,rows,refs,v,args.cooldown_s,numerical=True)
            report['workloads'][label]=dict(oracle_sha256=digest(refs),replay=result)
            evidence=check_target(target,refs[rid],result); report['targets'].append(evidence)
            print('TRIPWIRE',json.dumps(evidence),flush=True); write_json(args.out,report)
        passed=all(r['passed'] for r in report['targets']) and len(report['targets'])==len(TARGETS)
        report.update(phase='finished',complete=True,passed=passed,decision='tripwires-confirmed' if passed else 'investigate-tripwire')
    except Exception as exc:
        report.update(complete=False,error=repr(exc),traceback=traceback.format_exc()); raise
    finally: write_json(args.out,report)


if __name__=='__main__': main()
