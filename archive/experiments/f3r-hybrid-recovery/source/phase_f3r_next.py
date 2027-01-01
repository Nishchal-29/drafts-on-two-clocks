"""F.3R.2 regression-only guard pilot and F.3R.2c packed GEMM boundary pilot.

Run on the pinned Colab T4. Neither stage authorizes scheduler dispatch.
The pristine serial oracle is used exclusively for offline comparison.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import traceback

from phase_e_tools import read_json, write_json, sha256
from phase_f_tools import load_pinned
from phase_f3r import Probe, timed, totals, profiler_operators
from src.execution.f3r_next_plan import (ONE_SHOT, PERSISTENT, REGRESSION_IDS, guard_limit,
    persistent_policy, control_policy, bounded_chunk, boundary_grid, arm_exact,
    regression_summary, paired_gain, boundary_screen)
from src.execution.hybrid_plan import representative_cases


class TargetedProbe(Probe):
    """Optional persistent taint monitoring; base F.3R behavior is unchanged."""
    def guard_limit(self, policy):
        return guard_limit(policy)

    def guard_flags(self, dec, policy):
        dirty=super().guard_flags(dec,policy)
        persistent=persistent_policy(policy)
        for r,flag in zip(dec,dirty,strict=True):
            r.f3r_history=bool(getattr(r,'f3r_history',False) or flag)
            r.f3r_retain_reference=persistent
        return [r.f3r_history for r in dec] if persistent else dirty

    def keep_reference_cache(self,r):
        # Reuse the authoritative serial cache and catch up with committed
        # history on a future recheck. Clear it at completion; never share it.
        return bool(getattr(r,'f3r_retain_reference',False))

    def commit(self,r,ident):
        super().commit(r,ident)
        if r.is_finished:
            r.reference_cache=r.reference_token=None; r.reference_count=0


def expected_outputs(probe, rows):
    from tests.oracle import oracle_generate
    unique={r['request_id']:r for r in rows}
    return {rid:oracle_generate(probe.ctx,r['prompt_ids'],r['output_tokens']) for rid,r in unique.items()}


def regression_plans(probe,inputs):
    historical=representative_cases(inputs,20)
    return [dict(**historical[i],index=i,history=i%3,consecutive=False) for i in (4,11)]


def diagnostic_arm(probe,d,p,plan,expected,*,hybrid,policy,packed_cap=None):
    t=probe.torch;t.cuda.synchronize();t.cuda.reset_peak_memory_stats();base=t.cuda.memory_allocated()
    result=probe.continuation(d,p,plan['chunk'],hybrid=hybrid,policy=policy,expected=expected,
                              consecutive=plan['consecutive'],packed_cap=packed_cap)
    t.cuda.synchronize()
    # Includes numerical audit snapshots, explicitly not a production VRAM estimate.
    result['diagnostic_incremental_peak_mib']=(t.cuda.max_memory_allocated()-base)/2**20
    return result


def regression_stage(probe, inputs, args, report, diagnosis):
    plans=regression_plans(probe,inputs); assert tuple(p['case_id'] for p in plans)==REGRESSION_IDS
    rows=[]
    for plan in plans:
        pre=probe.by_id[plan['request_id']]
        rows.extend([pre,*probe.select_rows(plan['batch'],plan['index'],pre['request_id'])])
    expected=expected_outputs(probe,rows)
    report['cases']=[dict(**p,complete=False,controls={},policies={}) for p in plans]

    def run_policies(policies):
        for plan,item in zip(plans,report['cases'],strict=True):
            pre_row=probe.by_id[plan['request_id']]
            dec_rows=probe.select_rows(plan['batch'],plan['index'],pre_row['request_id'])
            dec,pre=probe.state(pre_row,dec_rows,plan['old_length'],history=plan['history'],
                                noncontiguous=plan['noncontiguous'],donor=probe.by_id.get(plan['donor_id']))
            snap=probe.snapshot(dec,pre)
            for policy in policies:
                control=control_policy(policy)
                if control not in item['controls']:
                    d,p=probe.restore(dec,pre,snap)
                    item['controls'][control]=diagnostic_arm(probe,d,p,plan,expected,hybrid=False,policy=control)
                d,p=probe.restore(dec,pre,snap)
                item['policies'][policy]=diagnostic_arm(probe,d,p,plan,expected,hybrid=True,policy=policy)
                print('REGRESSION',plan['case_id'],policy,'control',arm_exact(item['controls'][control]),
                      'hybrid',arm_exact(item['policies'][policy]),'repairs',item['policies'][policy]['events'],
                      'mismatches',item['policies'][policy]['mismatches'],flush=True)
                write_json(args.out,report)
            item['complete']=True
            del snap

    run_policies(ONE_SHOT)
    initial=regression_summary(report['cases'],ONE_SHOT)
    # Persistent monitoring is an ablation only for a threshold that failed
    # the one-shot comparison. Test the same policy in both contexts.
    persistent=[p for p in PERSISTENT if not initial['policies']['downstream-'+p.split('-')[-1]]['exact']]
    report['persistent_policies_tested']=persistent
    if persistent:
        for item in report['cases']:item['complete']=False
        run_policies(persistent)
    result=regression_summary(report['cases'],(*ONE_SHOT,*persistent))
    # Historical mismatches are derived only from diagnostic output for
    # offline reproducibility checks, never runtime policy decisions.
    matrix={r['name']:r for r in diagnosis['matrix']}
    observed=[report['cases'][0]['controls']['raw']['mismatches'].get('s0'),
              report['cases'][1]['policies']['raw']['mismatches'].get('s0')]
    historical=[matrix['E-selective-64+64']['mismatch'],matrix['F-hybrid-decode-drift12']['mismatch']]
    result['raw_failure_reproduced']=observed==historical and all(x is not None for x in historical)
    result['raw_observed_mismatches']=observed;result['historical_mismatches']=historical
    result['pilot_passing_policies']=[p for p in result['passing'] if p!='raw'] if result['raw_failure_reproduced'] else []
    result['note']='Two-case regression evidence only; not threshold selection or scheduler authorization.'
    report['summary']=result


def mixed_call(probe,d,p,c,method,*,audit=False):
    stat=totals(); probe.mixed(d,p,c,hybrid=method=='hybrid',stats=stat,audit=audit)
    return dict(decode=[r.output_ids[-1] for r in d],prefill=p.output_ids[-1] if p.output_ids else None,
                offset=p.prefill_offset,stats=stat)


def micro_boundary(probe,args,report):
    t=probe.torch; pre_row=probe.by_id['p0']; out=[]; skipped=[]
    # The same complete snapshot is restored before every C/arm trial, not
    # just reconstructed with similar lengths. The prefill remains intermediate.
    for b in range(1,8):
        dec,pre=probe.state(pre_row,probe.select_rows(b,2,pre_row['request_id']),128,history=1)
        snap=probe.snapshot(dec,pre)
        grid=boundary_grid(b);skipped.extend(r for r in grid if not r['valid'])
        valid=[r for r in grid if r['valid']]
        arms=[(r['chunk'],m) for r in valid for m in ('separate','hybrid')]
        samples={a:[] for a in arms}; predictions={a:[] for a in arms}
        def run(a,*,audit=False):
            d,p=probe.restore(dec,pre,snap);c,m=a
            if audit:
                result=mixed_call(probe,d,p,c,m,audit=True)
                result['finite_kv']=True;result['lengths_ok']=True
                for r in [*d,p]:
                    n=probe.cache.get_seq_length(r.kv_slot_id)
                    result['finite_kv']&=all(bool(t.isfinite(x[:,r.kv_slot_id,:,:n,:]).all().item()) for x in (probe.cache.k_cache,probe.cache.v_cache))
                    result['lengths_ok']&=n==(len(r.prompt_ids)+r.emitted_count-1 if r.prefill_done else r.prefill_offset)
                return result
            return timed(t,lambda:mixed_call(probe,d,p,c,m))
        for _ in range(args.warmups):
            for a in arms:run(a)
        orders=[]
        for rep in range(args.repeats):
            pivot=(rep+b)%len(arms);order=arms[pivot:]+arms[:pivot]
            if rep%2:order=list(reversed(order))
            orders.append([[c,m] for c,m in order])
            for a in order:
                prediction,sample=run(a);samples[a].append(sample);predictions[a].append(prediction)
        for r in valid:
            c=r['chunk'];m=r['packed_rows']; arms_samples={k:samples[(c,k)] for k in ('separate','hybrid')}
            a,z=run((c,'separate'),audit=True),run((c,'hybrid'),audit=True)
            def signature(v):return v['decode'],v['prefill'],v['offset']
            agreement=(signature(a)==signature(z) and all(signature(x)==signature(y) for x,y in
                        zip(predictions[(c,'separate')],predictions[(c,'hybrid')],strict=True)))
            invariant=all(x['finite_kv'] and x['lengths_ok'] and not any(x['stats'][k] for k in ('prefix_violations','nonfinite_margins')) for x in (a,z))
            row=dict(**r,old_length=128,final=False,matched_states=True,agrees=agreement,invariants=invariant,
                     samples=arms_samples,trial_orders=orders,
                     medians={k:median(x['wall_ms'] for x in v) for k,v in arms_samples.items()},
                     paired_gain_ms=paired_gain(arms_samples,'separate','hybrid'),
                     incremental_peak_mib={k:max(x['incremental_peak_mib'] for x in v) for k,v in arms_samples.items()})
            # Profile the rows just below/at/above the suspected boundary,
            # plus the existing C256 baseline, at representative B.
            if b in (1,4,7) and (m in (255,256,257) or c==256):
                d,p=probe.restore(dec,pre,snap)
                row['profile']=profiler_operators(probe,lambda:mixed_call(probe,d,p,c,'hybrid'))
                ops=row['profile'].get('operators',[])
                row['gemm_kernels']=[x for x in sorted(ops,key=lambda x:x['self_device_ms'],reverse=True) if 'gemm' in x['operator'].lower()]
                if c==256:
                    d,p=probe.restore(dec,pre,snap)
                    row['separate_profile']=profiler_operators(probe,lambda:mixed_call(probe,d,p,c,'separate'))
            out.append(row);report['micro_rows']=out;report['skipped_shapes']=skipped;write_json(args.out,report)
            print('BOUNDARY',b,'C',c,'M',m,'gain',round(row['paired_gain_ms'],2),'agrees',agreement,flush=True)
        del snap
    return out


COMPLETION_METHODS=('separate-256','hybrid-256','hybrid-cap256','hybrid-128')


def prompt_completion(probe, dec, pre, method):
    """Measure the whole remaining prompt, including residual scheduling steps."""
    hybrid=method!='separate-256'; requested=128 if method=='hybrid-128' else 256
    trace=[];start_offset=pre.prefill_offset;start_counts={r.request_id:r.emitted_count for r in dec}
    while not pre.prefill_done:
        active=[r for r in dec if not r.is_finished]
        c=min(requested,pre.remaining_prefill)
        if active and method=='hybrid-cap256':c=bounded_chunk(len(active),pre.remaining_prefill,requested)
        trace.append(dict(batch=len(active),chunk=c,packed_rows=len(active)+c if active and hybrid else None,
                          final=c==pre.remaining_prefill))
        if active:probe.mixed(active,pre,c,hybrid=hybrid)
        else:probe.prefill(pre,c)
    return dict(steps=trace,prefill_tokens=pre.prefill_offset-start_offset,first_token=pre.output_ids[0],
                decode_progress={r.request_id:r.emitted_count-start_counts[r.request_id] for r in dec})


def completion_stage(probe,args,report,regression):
    t=probe.torch; pre_row=probe.by_id['p0']; n=len(pre_row['prompt_ids']);assert n>=512
    out=[]; full=[]
    # Include all pilot-passing thresholds (not a threshold selected on s0).
    policies=['raw',*regression['summary']['pilot_passing_policies']]
    rows=[pre_row]
    for b in range(1,8):rows.extend(probe.select_rows(b,2,pre_row['request_id']))
    expected=expected_outputs(probe,rows)
    for b in range(1,8):
        dec_rows=probe.select_rows(b,2,pre_row['request_id'])
        for label,old in [('final-256',n-256),('long-remaining',128)]:
            noncontiguous=label=='long-remaining'
            dec,pre=probe.state(pre_row,dec_rows,old,history=1,noncontiguous=noncontiguous)
            snap=probe.snapshot(dec,pre); samples={m:[] for m in COMPLETION_METHODS}; progress={m:[] for m in COMPLETION_METHODS}
            def run(m):
                d,p=probe.restore(dec,pre,snap)
                return timed(t,lambda:prompt_completion(probe,d,p,m))
            for _ in range(args.warmups):
                for m in COMPLETION_METHODS:run(m)
            for rep in range(args.repeats):
                pivot=(b+rep)%len(COMPLETION_METHODS);order=COMPLETION_METHODS[pivot:]+COMPLETION_METHODS[:pivot]
                if rep%2:order=tuple(reversed(order))
                for m in order:
                    result,sample=run(m);samples[m].append(sample);progress[m].append(result)
            row=dict(batch=b,context=label,old_length=old,remaining=n-old,noncontiguous=noncontiguous,samples=samples,progress=progress,
                     medians={m:median(x['wall_ms'] for x in s) for m,s in samples.items()},
                     cap_gain_vs_uncapped_ms=paired_gain(samples,'hybrid-256','hybrid-cap256'),
                     cap_gain_vs_separate_ms=paired_gain(samples,'separate-256','hybrid-cap256'),
                     first_token_agrees=len({run['first_token'] for m in progress.values() for run in m})==1)
            assert all(x['prefill_tokens']==n-old for m in progress.values() for x in m)
            out.append(row);report['completion_rows']=out
            # Compare complete outputs against the pristine oracle from the
            # identical original prompt and decode histories, independently of timing.
            plan=dict(chunk=256,consecutive=True); item=dict(batch=b,context=label,noncontiguous=noncontiguous,
                                                          policies={},controls={},matched_partition_controls={})
            def numerical(hybrid,policy,cap=None):
                d,p=probe.restore(dec,pre,snap)
                return diagnostic_arm(probe,d,p,plan,expected,hybrid=hybrid,policy=policy,packed_cap=cap)
            for policy in policies:
                control=control_policy(policy)
                if control not in item['controls']:item['controls'][control]=numerical(False,control)
                uncapped=numerical(True,policy);capped=numerical(True,policy,256)
                item['policies'][policy]=dict(exact=arm_exact(capped) and arm_exact(item['controls'][control]),
                                              capped=capped,uncapped=uncapped,control_exact=arm_exact(item['controls'][control]))
                # If capped hybrid fails, determine whether the same altered
                # prefill partition also fails independently of hybrid GEMMs.
                # This is a diagnostic ablation, not a way to relax exactness.
                if not arm_exact(capped) and control not in item['matched_partition_controls']:
                    item['matched_partition_controls'][control]=numerical(False,control,256)
            full.append(item);report['full_budget_rows']=full;write_json(args.out,report)
            print('PROMPT',b,label,'median',row['medians'],'cap gain',round(row['cap_gain_vs_uncapped_ms'],2),
                  'exact',{p:x['exact'] for p,x in item['policies'].items()},flush=True)
            del snap
    return out,full


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('regressions','boundary'),required=True)
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'));p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    p.add_argument('--diagnosis',type=Path,default=Path('results/phase_f3r_diagnosis.json'))
    p.add_argument('--regressions',type=Path,default=Path('results/phase_f3r_regressions.json'))
    p.add_argument('--out',type=Path);p.add_argument('--repeats',type=int,default=5);p.add_argument('--warmups',type=int,default=1)
    args=p.parse_args();args.out=args.out or Path('results')/f'phase_f3r_{args.stage}.json'
    allowed_prefix='phase_f3r_'+args.stage
    if (args.out.resolve().parent!=Path('results').resolve() or not args.out.name.startswith(allowed_prefix)
            or args.out.suffix!='.json' or args.repeats<3 or args.warmups<1):p.error('Use a separate stage results JSON, >=3 repeats and >=1 warmup')
    fingerprints=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    def require(path,stage):
        d=read_json(path)
        if d.get('stage')!=stage or not d.get('complete') or not d.get('canary_exact') or d.get('fingerprints')!=fingerprints:
            p.error(f'Complete matching {stage} evidence required: {path}')
        if path.resolve()==args.out.resolve():p.error('Do not overwrite prerequisite evidence')
        return d
    diagnosis=require(args.diagnosis,'diagnose');regression=None
    if args.stage=='boundary':
        regression=require(args.regressions,'regressions')
        if regression.get('diagnosis_sha256')!=sha256(args.diagnosis):p.error('Regression evidence is from a different diagnosis')
    report=dict(stage=args.stage,complete=False,canary_exact=False,fingerprints=fingerprints,
                diagnosis_sha256=sha256(args.diagnosis),settings=dict(repeats=args.repeats,warmups=args.warmups,padding=False),
                scheduler_authorized=False)
    if regression is not None:report['regressions_sha256']=sha256(args.regressions)
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        canary=read_json(args.canary);req=canary['request']
        assert oracle_generate(ctx,req['prompt_ids'],req['output_tokens'])==canary['expected_token_ids']
        report['canary_exact']=True; inputs=read_json(args.inputs)
        with torch.inference_mode():
            probe=TargetedProbe(ctx,inputs)
            if args.stage=='regressions':regression_stage(probe,inputs,args,report,diagnosis)
            else:
                micro=micro_boundary(probe,args,report)
                completion,exact=completion_stage(probe,args,report,regression)
                report['summary']=dict(boundary_screen=boundary_screen(micro,completion,exact,regression['summary']['pilot_passing_policies']),
                    note='Pilot only. Need expanded full exactness and guarded timing before scheduler integration.')
        report['complete']=True;write_json(args.out,report);print('SUMMARY',json.dumps(report['summary']),flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc())
        write_json(args.out,report);raise


if __name__=='__main__':main()
