"""F.3R.6: one pinned T4 run; calibration, aligned 98-case gate, fresh ties.

Experimental only. Never inject mined logits/tokens into runtime. No Q16,
block recovery, two-stage guard, padding, speculation or scheduler changes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import traceback

from phase_e_tools import read_json, write_json, sha256
from phase_f_tools import load_pinned
from phase_f3r_tie_recovery import TieProbe, spec, setup_plans, oracle_traces, measured
from src.execution.f3r_adaptive_plan import validation_plans
from src.execution.f3r_tie_plan import LIMIT, valid_arm, paired_gain
from src.execution.f3r_qualify_plan import (AA_IDS, ARMS, BLOCK, STRESS_SEEDS, MINE_LIMIT,
    METRICS, aligned_dispatch, margin_audit, calibrate, compare_case, stress_plans,
    high_id_winner)


class QualificationProbe(TieProbe):
    def choose_dispatch(self,batch,pre,mode,requested):
        if mode=='adaptive' and self.aligned:
            d=aligned_dispatch(batch,pre.remaining_prefill,pre.prefill_offset,requested)
            if self.audit:
                self.dispatch_audit.append(dict(old_length=pre.prefill_offset,remaining=pre.remaining_prefill,
                    **vars(d)))
            return d
        return super().choose_dispatch(batch,pre,mode,requested)

    def trajectory(self,dec,pre,mode,threshold,recovery,reference_mib,*,aligned=True,**kw):
        self.aligned=aligned;self.dispatch_audit=[];old=pre.prefill_offset
        r=super().trajectory(dec,pre,mode,threshold,recovery,reference_mib,**kw)
        if kw.get('audit'):
            r['dispatch_audit']=self.dispatch_audit
            ok=True; boundaries=[]
            for step in r['steps']:
                end=old+step['chunk']
                if step['mode']=='hybrid':
                    boundary=step['final'] or (old%BLOCK==0 and step['chunk']%BLOCK==0 and end%BLOCK==0)
                    ok &= boundary and step['packed_rows']<=256
                    boundaries.append(dict(start=old,end=end,chunk=step['chunk'],final=step['final'],
                                           aligned=bool(boundary),packed_rows=step['packed_rows']))
                old=end
            r['hybrid_boundaries']=boundaries;r['alignment_ok']=bool(ok)
        return r


def arms():
    return {f'{mode}-{g}':spec(mode,g) for mode in ('separate','adaptive') for g in ('raw','positive')}


def compact(c):
    for a in c['arms'].values():
        a['margin_audit']=margin_audit(a.pop('trace'))
    return c


def run_item(probe,plan,variants,oracle,args,report,group,**kw):
    c=compact(measured(probe,plan,variants,oracle,args,**kw))
    report[group].append(c);write_json(args.out,report)
    return c


def aggregate(cases,name):
    audits=[c['arms'][name]['margin_audit'] for c in cases if name in c['arms']]
    counters=('exposed_rows','excluded_prefix','fast_zero_rows','zero_flips','positive_to_zero',
              'positive_to_zero_flips','zero_to_positive','zero_to_positive_flips','high_id_tiny_oracle',
              'high_id_collapses','high_id_to_lower_zero_flips','nonfinite')
    keys={tuple(k) for a in audits for k in a['zero_keys']}
    flips={tuple(k) for a in audits for k in a['zero_flip_keys']}
    return dict(**{k:sum(a[k] for a in audits) for k in counters},
                distinct_zero=len(keys),distinct_zero_flips=len(flips),zero_keys=sorted(keys),
                zero_flip_keys=sorted(flips),trajectories=len(audits),
                trajectories_with_zero=sum(bool(a['distinct_zero']) for a in audits),
                max_distinct_zero_per_trajectory=max((a['distinct_zero'] for a in audits),default=0))


def corroborate_oracles(probe,plans,oracle):
    """Reference traces must agree with the independent canary definition.

    The trace uses the same canonical 128-token serial prefill as tests.oracle;
    only the top-2 logit collection is additional. No result enters dispatch.
    """
    ids={r for p in plans for r in [p['request_id'],*p['decode_ids']]}
    assert ids<=set(oracle)
    assert all(len(oracle[r])==probe.by_id[r]['output_tokens'] for r in ids)


def qualify(probe,inputs,args,report,prior,recovery):
    from tools import fixtures
    historical,pilot,heldout=setup_plans(probe,inputs,prior)
    by_case={p['case_id']:p for p in [*pilot,*heldout]}
    extra={}
    for seed in prior['stress_seeds']:
        for family,rows in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).items():
            extra[f'{family}-seed{seed}']=[dict(r,request_id=f'{seed}:{r["request_id"]}') for r in rows]
    full,skipped=validation_plans(inputs,extra,probe.cache.max_seq_len,'full')
    assert len(full)==98, f'Expected 98 unchanged full-suite plans, got {len(full)}'
    report.update(calibration_cases=[],historical=[],alignment_cases=[],cases=[],stress_cases=[],
                  full_plan=full,skipped_lengths=skipped,case_ids=[p['case_id'] for p in full],
                  calibration_ids=list(AA_IDS),stress_seeds=list(STRESS_SEEDS),
                  alignment_ids=['anchor-002','anchor-008','prefix-hit-027'])
    # A/A measurement happens BEFORE any full-suite benchmark; the tolerance
    # is saved and fingerprinted, never recomputed from candidate outcomes.
    aa_plans=[by_case[k] for k in AA_IDS]
    oracle=oracle_traces(probe,aa_plans)
    aa=SimpleNamespace(**{**vars(args),'repeats':7})
    aa_arms={f'separate-positive-{name}':spec('separate','positive') for name in ('A','B')}
    report['phase']='F.3R.6.3-calibration'
    for p in aa_plans:run_item(probe,p,aa_arms,oracle,aa,report,'calibration_cases')
    calibration=calibrate(report['calibration_cases'])
    report['calibration']=calibration
    report['calibration_sha256']=hashlib.sha256(json.dumps(calibration,sort_keys=True,allow_nan=False).encode()).hexdigest()
    write_json(args.out,report)
    print('LOCKED A/A',json.dumps(calibration,allow_nan=False),flush=True)
    # Complete the shared offline oracle cache for all non-mined trajectories.
    coverage_plans=[*historical,*full,*[by_case[k] for k in report['alignment_ids']]]
    missing={rid for p in coverage_plans for rid in [p['request_id'],*p['decode_ids']]}-set(oracle)
    oracle.update(oracle_traces(probe,[dict(request_id=rid,decode_ids=[]) for rid in sorted(missing)]))
    corroborate_oracles(probe,coverage_plans,oracle)
    report['phase']='F.3R.6.1-historical-and-alignment'
    hist_arms=arms()
    hist_arms.update({f'legacy-{mode}-{g}':spec(mode,g) for mode in ('separate','hybrid') for g in ('raw','positive')})
    for p in historical:run_item(probe,p,hist_arms,oracle,args,report,'historical',historical=True)
    observed=[report['historical'][0]['arms']['legacy-separate-raw']['mismatches'].get('s0'),
              report['historical'][1]['arms']['legacy-hybrid-raw']['mismatches'].get('s0')]
    reproduced=observed==recovery['summary']['observed'] and all(x is not None for x in observed)
    report['historical_reproduction']=dict(observed=observed,reproduced=reproduced)
    align_arms={'adaptive-positive-aligned':spec('adaptive','positive'),
                'adaptive-positive-unaligned':dict(**spec('adaptive','positive'),aligned=False)}
    for k in report['alignment_ids']:run_item(probe,by_case[k],align_arms,oracle,args,report,'alignment_cases')
    # Actual qualification uses only the frozen aligned policy and four arms.
    report['phase']='F.3R.6.1-full-shortlist'
    for p in full:run_item(probe,p,arms(),oracle,args,report,'cases')
    # New untouched seeds. Mine the serial oracle first, run every qualifying
    # feasible request in its own mixed-final context including offset zero.
    report['phase']='F.3R.6.2-tie-rich';report['mining']=[]
    for seed in STRESS_SEEDS:
        rows=[dict(r,request_id=f'{seed}:{r["request_id"]}')
              for group in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).values() for r in group]
        valid=[r for r in rows if len(r['prompt_ids'])+r['output_tokens']-1<=probe.cache.max_seq_len-1]
        probe.by_id.update({r['request_id']:r for r in valid})
        traces=oracle_traces(probe,[dict(request_id=r['request_id'],decode_ids=[]) for r in valid])
        plans,targets=stress_plans(valid,traces,seed)
        mine=dict(seed=seed,eligible_requests=len(valid),scanned_offsets=sum(map(len,traces.values())),
                  infeasible_request_ids=[r['request_id'] for r in rows if r not in valid],
                  plans=plans,targets=targets,high_id_targets=sum(high_id_winner(x) for x in targets))
        report['mining'].append(mine);write_json(args.out,report)
        print('MINED',seed,len(plans),'requests',len(targets),'offsets',mine['high_id_targets'],'higher-ID winners',flush=True)
        for p in plans:run_item(probe,p,arms(),traces,args,report,'stress_cases')
    report['summary']=summarize(report)
    report['phase']='finished'


def summarize(report):
    cases=report['cases'];stress=report['stress_cases'];hist=report['historical'];cal=report['calibration']
    all_selected=[*hist,*cases,*stress]
    complete=(len(cases)==98 and {c['case_id'] for c in cases}==set(report['case_ids'])
              and len(hist)==2 and {c['case_id'] for c in hist}=={'drift-05','drift-12'}
              and all(c['complete'] for c in all_selected)
              and {x['seed'] for x in report['mining']}==set(STRESS_SEEDS))
    numerical=all(valid_arm(c['arms'][k]) for c in all_selected for k in ('adaptive-positive','separate-positive'))
    historical_exact=all(valid_arm(c['arms'][k]) for c in hist for k in ('legacy-separate-positive','legacy-hybrid-positive'))
    align_exact=all(valid_arm(c['arms']['adaptive-positive-aligned']) and c['arms']['adaptive-positive-aligned']['alignment_ok']
                    for c in report['alignment_cases']) and len(report['alignment_cases'])==len(report['alignment_ids'])
    alignment_ok=align_exact and all(c['arms'][k]['alignment_ok'] for c in all_selected for k in ('adaptive-raw','adaptive-positive'))
    comparisons=[compare_case(c,cal) for c in cases]
    gains=[c['gains']['separate-raw']['full_ms'] for c in comparisons]
    median_gain=median(gains) if gains and all(g is not None for g in gains) else None
    active=[c for c in cases if c['arms']['adaptive-positive']['hybrid_steps']]
    batches=sorted({s['batch'] for c in active for s in c['arms']['adaptive-positive']['steps'] if s['mode']=='hybrid'})
    consecutive=sorted({c['batch'] for c in active if c['context']=='consecutive-64' and c['arms']['adaptive-positive']['max_consecutive']>=8})
    prefix_hits=sum(c['donor_id'] is not None for c in active)
    coverage_ok=batches==list(range(1,8)) and consecutive==list(range(1,8)) and prefix_hits>0
    margin_summaries={group:{k:aggregate(rows,k) for k in keys} for group,rows,keys in (
        ('historical',hist,(*ARMS,'legacy-separate-raw','legacy-hybrid-raw')),
        ('full',cases,ARMS),('stress',stress,ARMS))}
    zero_flips=sum(a['zero_flips'] for group in margin_summaries.values() for a in group.values())
    nonfinite=sum(c['arms']['adaptive-positive']['margin_audit']['nonfinite'] for c in all_selected)
    stress_records=[]
    for mine in report['mining']:
        seed=mine['seed'];rows=[c for c in stress if c['seed']==seed]
        targets={(t['request_id'],t['offset']) for t in mine['targets']}
        # The target itself must have been exposed (not merely a context row).
        seen={tuple(k) for c in rows for k in c['arms']['adaptive-positive']['margin_audit']['exposed_mined_keys']
              if k[0]==c['request_id'] and c['arms']['adaptive-positive']['hybrid_steps']}
        expected_ids={p['case_id'] for p in mine['plans']}
        exposed_high=sum(high_id_winner(t) and (t['request_id'],t['offset']) in seen for t in mine['targets'])
        stress_records.append(dict(seed=seed,planned=len(expected_ids),completed=len(rows),targets=len(targets),
            exposed_targets=len(targets&seen),missing_targets=sorted(targets-seen),exposed_high_id=exposed_high,
            complete=len(rows)==len(expected_ids) and {c['case_id'] for c in rows}==expected_ids,
            margin_audit=aggregate(rows,'adaptive-positive')))
    stress_coverage=(len(stress_records)==len(STRESS_SEEDS) and all(s['complete'] and not s['missing_targets'] for s in stress_records)
                     and sum(s['targets']>0 for s in stress_records)>=2 and sum(s['exposed_high_id'] for s in stress_records)>0)
    fallback=[c for c in comparisons if not c['hybrid']]
    active_comparisons=[c for c in comparisons if c['hybrid']]
    checks=dict(complete=bool(complete),historical_reproduced=report['historical_reproduction']['reproduced'],
        historical_exact=historical_exact,numerical_exact=numerical,alignment_ok=alignment_ok,
        calibration_passed=cal['passed'],coverage_ok=coverage_ok,stress_coverage=stress_coverage,
        zero_shortcut_not_disproved=zero_flips==0,finite_margin_audit=nonfinite==0,
        median_gain_ok=median_gain is not None and median_gain>=15.,
        fallback_gate=bool(fallback) and all(not c['violations'] and c['fallback_equivalent'] for c in fallback),
        hybrid_latency_gate=bool(active_comparisons) and all(not c['violations'] for c in active_comparisons))
    eligible=all(checks.values())
    stress_gains=[paired_gain(c['arms']['adaptive-positive'],c['arms']['separate-raw'],'full_ms') for c in stress]
    return dict(checks=checks,ready_for_scheduler_pilot=eligible,scheduler_authorized=False,
        decision='GO: opt-in scheduler pilot' if eligible else 'NO-GO: investigate failed qualification checks',
        failed_checks=[k for k,v in checks.items() if not v],median_gain_ms=median_gain,
        hybrid_cases=len(active),fallback_cases=len(fallback),batches=batches,consecutive_64_batches=consecutive,
        prefix_hit_hybrid_cases=prefix_hits,exact_cases={k:sum(valid_arm(c['arms'][k]) for c in cases) for k in ARMS},
        paired_cases=comparisons,margin_audits=margin_summaries,zero_flip_observations=zero_flips,
        stress_by_seed=stress_records,stress_exact_cases=sum(valid_arm(c['arms']['adaptive-positive']) for c in stress),
        stress_cases=len(stress),stress_median_gain_ms=median(stress_gains) if stress_gains and all(v is not None for v in stress_gains) else None,
        stress_worst_gain_ms=min(stress_gains) if stress_gains and all(v is not None for v in stress_gains) else None,
        alignment_comparisons=[dict(case_id=c['case_id'],aligned=c['arms']['adaptive-positive-aligned']['steps'],
          unaligned=c['arms']['adaptive-positive-unaligned']['steps'],gain_ms=paired_gain(c['arms']['adaptive-positive-aligned'],c['arms']['adaptive-positive-unaligned'],'full_ms')) for c in report['alignment_cases']],
        note='Zero counts are per matched trajectory, not full scheduler replay. Stress is deliberately enriched, not prevalence. No automatic guard change or scheduler promotion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'))
    p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    for name in ('prior-recovery','prior-pilot','guards','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmups',type=int,default=1)
    p.add_argument('--reference-mib',type=float,default=128.)
    args=p.parse_args()
    if (args.out.exists() or args.out.resolve().parent!=Path('results').resolve()
        or not args.out.name.startswith('phase_f3r_qualify') or args.out.suffix!='.json'
        or args.repeats<3 or args.warmups<1 or not math.isfinite(args.reference_mib) or args.reference_mib<0):
        p.error('Use a new phase_f3r_qualify*.json in results, >=3 repeats and >=1 warmup')
    fp=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    def require(path,stage):
        d=read_json(path)
        if d.get('stage')!=stage or not d.get('complete') or not d.get('canary_exact') or d.get('fingerprints')!=fp:
            p.error(f'Complete matching {stage} required: {path}')
        return d
    r=require(args.prior_recovery,'recovery');v=require(args.prior_pilot,'validation');g=require(args.guards,'guards')
    rh=sha256(args.prior_recovery);vh=sha256(args.prior_pilot)
    positive=g['summary']['policies']['positive']
    if not (v['recovery_sha256']==rh and g['prior_recovery_sha256']==rh and g['prior_pilot_sha256']==vh
            and v['settings']['suite']=='pilot' and r['environment']==v['environment']==g['environment']
            and all(d['settings']['reference_mib']==args.reference_mib for d in (r,v,g))
            and r['summary']['raw_failure_reproduced'] and g['summary']['raw_failure_reproduced']
            and positive['historical_exact'] and positive['validation_exact'] and positive['zero_shortcut_not_disproved']):
        p.error('Prior F.3R.4 and F.3R.5 evidence must match and support the positive guard')
    report=dict(stage='qualify',complete=False,canary_exact=False,scheduler_authorized=False,fingerprints=fp,
                prior_recovery_sha256=rh,prior_pilot_sha256=vh,guards_sha256=sha256(args.guards),
                settings=dict(repeats=args.repeats,aa_repeats=7,warmups=args.warmups,reference_mib=args.reference_mib,
                    margin=LIMIT,stress_mine_margin=MINE_LIMIT,block_alignment=BLOCK,max_packed_rows=256,
                    min_gain_ms=15.,padding=False,serial_repairs_only=True,guard_sources=['mixed','final','q1']))
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        if env!=v['environment']:raise RuntimeError('Pinned environment differs from previous experiments')
        c=read_json(args.canary)
        assert oracle_generate(ctx,c['request']['prompt_ids'],c['request']['output_tokens'])==c['expected_token_ids']
        report['canary_exact']=True
        inputs=read_json(args.inputs)
        with torch.inference_mode():qualify(QualificationProbe(ctx,inputs),inputs,args,report,v,r)
        report['complete']=True;write_json(args.out,report)
        print('QUALIFICATION',report['summary']['decision'],json.dumps(report['summary']['checks'],allow_nan=False),flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report);raise


if __name__=='__main__':main()
