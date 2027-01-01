"""F.3R.7: bounded repair qualification; no production scheduler changes.

Reuse the exact F.3R.6 snapshots/plans, guard threshold and locked noise band.
Select recovery using real repair-heavy trajectories (not synthetic offsets),
then test tiny final-chunk dispatch and repeat the timing failures. Only run
the 98-case confirmation when the predeclared targeted gates pass.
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
from phase_f3r_adaptive import AdaptiveProbe
from phase_f3r_qualify import QualificationProbe, run_item, corroborate_oracles
from phase_f3r_tie_recovery import setup_plans, spec, oracle_traces
from src.execution.f3r_adaptive_plan import validation_plans
from src.execution.f3r_tie_plan import LIMIT, paired_gain
from src.execution.f3r_qualify_plan import STRESS_SEEDS, BLOCK
from src.execution.f3r_recovery_qualify_plan import (BASE, POLICIES, TAIL_MIN, tail_dispatch,
    target_groups, policy_arm_ok, select_recovery, comparison, passes_comparison, stress_coverage, full_gate)


class RecoveryProbe(QualificationProbe):
    def trajectory(self,dec,pre,mode,threshold,recovery,reference_mib,*,repair_policy='serial',min_chunk=0,**kw):
        if repair_policy not in ('serial',*POLICIES) or min_chunk not in (0,TAIL_MIN):raise ValueError('Invalid recovery policy')
        self.repair_policy=repair_policy;self.min_chunk=min_chunk
        return super().trajectory(dec,pre,mode,threshold,recovery,reference_mib,**kw)

    def reset_run(self,*args,**kw):
        super().reset_run(*args,**kw)
        self.stats.update(skipped_prefill_heads=0,skipped_prefill_logit_rows=0,
            deferred_history_rows=0,retained_block_bypasses=0,repair_signatures=[])

    def choose_dispatch(self,batch,pre,mode,requested):
        if self.min_chunk and mode=='adaptive' and self.aligned:
            d=tail_dispatch(batch,pre.remaining_prefill,pre.prefill_offset,requested,self.min_chunk)
            if self.audit:self.dispatch_audit.append(dict(old_length=pre.prefill_offset,remaining=pre.remaining_prefill,**vars(d)))
            return d
        return super().choose_dispatch(batch,pre,mode,requested)

    def build_reference(self,r):
        if self.repair_policy!='serial-opt':return super().build_reference(r)
        # Same pinned decoder and canonical 128-token partition, but don't
        # execute the unused vocabulary projection on intermediate chunks.
        # The FINAL chunk retains the original full-logits GEMM shape.
        cache=None;model=self.selective.model
        for start in range(0,len(r.prompt_ids),128):
            ids=self.tensor(r.prompt_ids[start:start+128])
            if start+128<len(r.prompt_ids):
                with self.selective.fusion.unfused():
                    out=model.model(input_ids=ids,past_key_values=cache,use_cache=True,return_dict=True)
                self.stats['skipped_prefill_heads']+=1
                self.stats['skipped_prefill_logit_rows']+=ids.shape[1]
            else:
                out=self.selective._serial_forward(ids,cache,'prefill')
            cache=out.past_key_values
        return cache,out.logits[:,-1,:].argmax(dim=-1,keepdim=True),1

    def catchup_reference(self,r,cache,token,count):
        if self.repair_policy!='serial-opt':return super().catchup_reference(r,cache,token,count)
        n=len(r.output_ids)
        if n==0:
            assert count==1
            return cache,token,count
        assert 1<=count<=n
        # Teacher-force ONLY already committed history, one token per model
        # forward; identical Q=1 shape. Validate every reference prediction
        # together before returning the private cache or predicting/committing
        # the next token. A disagreement is unresolved, never overwritten.
        history=self.tensor(r.output_ids);first=count-1;predictions=[token]
        while count<n:
            out=self.selective._serial_forward(history[:,count-1:count],cache,'catchup')
            cache=out.past_key_values;token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
            predictions.append(token);count+=1
        observed=self.torch.cat(predictions,dim=1).flatten().tolist()
        expected=r.output_ids[first:n]
        assert len(observed)==len(expected)
        for i,(a,b) in enumerate(zip(observed,expected,strict=True),first):
            if a!=b:raise RuntimeError(f'Serial target disagrees with previously committed token at position {i} for request {r.request_id}')
        self.stats['deferred_history_rows']+=len(expected)
        return cache,token,count

    def canonical_audit(self,r,ident):
        """Independent original canonical forwards; audit only, never runtime feedback."""
        ref,token,_=AdaptiveProbe.build_reference(self,r)
        prefix=True
        for expected in r.output_ids:
            prefix &= int(token.item())==expected
            out=self.selective._serial_forward(self.tensor([expected]),ref,'catchup')
            ref=out.past_key_values;token=out.logits[:,-1,:].argmax(dim=-1,keepdim=True)
        length=ref.get_seq_length();slot=r.kv_slot_id
        assert length==self.cache.get_seq_length(slot)==len(r.prompt_ids)+len(r.output_ids)
        t=self.torch;finite=True;bitwise=True;delta=0.
        for i,layer in enumerate(ref.layers):
            for x,y in ((self.cache.k_cache[i,slot,:,:length,:],layer.keys[0,:,:length,:]),
                        (self.cache.v_cache[i,slot,:,:length,:],layer.values[0,:,:length,:])):
                finite &= bool(t.isfinite(x).all().item()) and bool(t.isfinite(y).all().item())
                bitwise &= bool(t.equal(x,y))
                d=float((x.float()-y.float()).abs().max().item())
                if math.isfinite(d):delta=max(delta,d)
                else:finite=False
        return dict(prefix_exact=bool(prefix),prediction_exact=int(token.item())==ident,
                    serial_token=int(token.item()),kv_bitwise=bool(bitwise),finite=bool(finite),kv_max_abs=delta if finite else None)

    def repair(self,r,predicted,stats,events,margin,source='q1'):
        # Prefer an existing genuinely canonical checkpoint over rebuilding
        # from scratch with a block. Never treat accepted block KV as exact.
        block=self.block
        if block is not None and r.reference_cache is not None:
            self.block=None;stats['retained_block_bypasses']+=1
        try:ident=super().repair(r,predicted,stats,events,margin,source)
        finally:self.block=block
        e=events[-1]
        if self.audit and self.repair_policy=='serial-opt':e['canonical_audit']=self.canonical_audit(r,ident)
        # Require timed and audit repair identities AND decisions, not just counts.
        stats['repair_signatures'].append([e['request_id'],e['offset'],source,int(predicted),int(ident),
            bool(e.get('block',{}).get('accepted')),e.get('block',{}).get('fallback_reason')])
        return ident


def variant(policy='serial',*,mode='adaptive',min_chunk=0,guard='positive'):
    block='all' if policy.startswith('block-') else None
    return dict(**spec(mode,guard,block=block,strict=policy=='block-strict'),repair_policy=policy,min_chunk=min_chunk)


def controls():
    return {'separate-raw':variant(mode='separate',guard='raw'),'separate-positive':variant(mode='separate')}


def recovery_arms():
    return {**controls(),BASE:variant(),**{'adaptive-'+k:variant(k) for k in POLICIES}}


def plans_from_prior(probe,inputs,prior,pilot):
    from tools import fixtures
    historical,_,_=setup_plans(probe,inputs,pilot)
    extra={}
    for seed in pilot['stress_seeds']:
        for family,rows in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).items():
            extra[f'{family}-seed{seed}']=[dict(r,request_id=f'{seed}:{r["request_id"]}') for r in rows]
    full,skipped=validation_plans(inputs,extra,probe.cache.max_seq_len,'full')
    if full!=prior['full_plan'] or skipped!=prior['skipped_lengths']:raise ValueError('F.3R.6 full plan drift')
    stress=[]
    for m in prior['mining']:
        seed=m['seed']
        rows=[dict(r,request_id=f'{seed}:{r["request_id"]}') for group in fixtures(inputs,probe.ctx.target.config.vocab_size,seed).values() for r in group]
        valid=[r for r in rows if len(r['prompt_ids'])+r['output_tokens']-1<=probe.cache.max_seq_len-1]
        if len(valid)!=m['eligible_requests']:raise ValueError('Stress fixture drift')
        probe.by_id.update({r['request_id']:r for r in valid});stress.extend(m['plans'])
    return historical,full,stress


def add_oracles(probe,plans,oracle):
    ids={r for p in plans for r in [p['request_id'],*p['decode_ids']]}
    missing=ids-set(oracle)
    if missing:oracle.update(oracle_traces(probe,[dict(request_id=rid,decode_ids=[]) for rid in sorted(missing)]))
    corroborate_oracles(probe,plans,oracle)


def run_targeted(probe,inputs,args,report,prior,pilot):
    groups=target_groups(prior);historical,full,stress=plans_from_prior(probe,inputs,prior,pilot)
    by_case={p['case_id']:p for p in [*historical,*full,*stress]}
    report.update(groups=groups,case_ids=[p['case_id'] for p in full],mining=prior['mining'],
                  recovery_cases=[],historical=[],timing_cases=[],tail_stress=[],full_cases=[])
    core=[by_case[k] for k in groups['repair']+groups['stress']];oracle={}
    add_oracles(probe,[*historical,*core],oracle)
    # Recheck all mined target margins and IDs from the saved, unmodified
    # prompts. These values never enter runtime repair/dispatch decisions.
    for m in prior['mining']:
        for target in m['targets']:
            ref=oracle[target['request_id']][target['offset']]
            if any(ref[k]!=target[k] for k in ('token','margin','top2_ids')):raise ValueError('Mined serial target drift')
    report['phase']='historical';observed=[]
    for p in historical:
        mode='separate' if p['case_id']=='drift-05' else 'hybrid'
        h={**recovery_arms(),'legacy-raw':variant(mode=mode,guard='raw'),
           'legacy-serial':variant(mode=mode),**{'legacy-'+k:variant(k,mode=mode) for k in POLICIES}}
        c=run_item(probe,p,h,oracle,args,report,'historical',historical=True)
        observed.append(c['arms']['legacy-raw']['mismatches'].get('s0'))
    historical_trials=all(all(t['mismatches'].get('s0')==expected for t in c['arms']['legacy-raw']['trials'])
                          for c,expected in zip(report['historical'],prior['historical_reproduction']['observed'],strict=True))
    report['historical_reproduction']=dict(observed=observed,trials_reproduced=historical_trials,
        reproduced=observed==prior['historical_reproduction']['observed'] and all(x is not None for x in observed) and historical_trials)
    report['phase']='recovery-candidates'
    stress_bad={c['case_id']:c['arms']['adaptive-raw']['mismatches'] for c in prior['stress_cases'] if not c['arms']['adaptive-raw']['exact']}
    if len(stress_bad)!=2:raise ValueError('Expected two held-out raw failures')
    for p in core:
        arms=recovery_arms()
        if p['case_id'] in stress_bad:arms['adaptive-raw']=variant(guard='raw')
        run_item(probe,p,arms,oracle,args,report,'recovery_cases')
    # Require both real stress flips to be corrected and all mined offsets
    # exposed for *each* eligible recovery. Legacy paths are audited too.
    rows=[*report['historical'],*report['recovery_cases']]
    stress_rows=[c for c in report['recovery_cases'] if c['context']=='tie-rich']
    raw_observed={c['case_id']:c['arms']['adaptive-raw']['mismatches'] for c in stress_rows if 'adaptive-raw' in c['arms']}
    stress_trials=all(all(t['mismatches']==stress_bad[c['case_id']] for t in c['arms']['adaptive-raw']['trials'])
                      for c in stress_rows if 'adaptive-raw' in c['arms'])
    report['stress_reproduction']=dict(expected=stress_bad,observed=raw_observed,trials_reproduced=stress_trials,
        reproduced=raw_observed==stress_bad and stress_trials)
    selection=select_recovery(rows,groups['repair'])
    for k,v in selection['policies'].items():
        cov=stress_coverage(stress_rows,prior['mining'],'adaptive-'+k)
        legacy=all(policy_arm_ok(c['arms']['legacy-'+k],k) for c in report['historical'])
        v.update(stress_coverage=cov,legacy_exact=legacy)
        v['eligible'] &= cov['passed'] and legacy and report['historical_reproduction']['reproduced'] and report['stress_reproduction']['reproduced']
    eligible=[k for k,v in selection['policies'].items() if v['eligible']]
    chosen=max(eligible,key=lambda k:selection['policies'][k]['saved_guard_ms']) if eligible else 'serial'
    selection.update(selected=chosen,accelerated=bool(eligible));report['recovery_selection']=selection
    candidate=BASE if chosen=='serial' else 'adaptive-'+chosen
    base_cov=stress_coverage(stress_rows,prior['mining'],candidate)
    # The original 7 fallback failures and 5 hybrid/no-repair failures get
    # seven paired trials, not a larger post-hoc timing band.
    report['phase']='timing-confirmation';timing=[by_case[k] for k in groups['fallback']+groups['hybrid_no_repair']]
    add_oracles(probe,timing,oracle)
    seven=SimpleNamespace(**{**vars(args),'repeats':7})
    for p in timing:
        arms={**controls(),'candidate':variant(chosen),'candidate-tail16':variant(chosen,min_chunk=TAIL_MIN)}
        run_item(probe,p,arms,oracle,seven,report,'timing_cases')
    # A shape-only cutoff can hide a stress flip: measure its effect on every
    # saved stress plan whose *actual* initial remaining chunk is <16.
    # Unchanged stress plans were already measured with the selected recovery.
    report['phase']='tiny-tail-stress';small=[p for p in stress if p['remaining']<TAIL_MIN]
    for p in small:
        run_item(probe,p,{**controls(),'candidate':variant(chosen),'candidate-tail16':variant(chosen,min_chunk=TAIL_MIN)},oracle,args,report,'tail_stress')
    cal=prior['calibration'];timing_rows=report['timing_cases']
    comparisons={k:[comparison(c,k,cal) for c in timing_rows] for k in ('candidate','candidate-tail16')}
    # Tail16 may be selected only on complete actual paired observations,
    # exactness (including small stress), and no worse gate violations. Prefer
    # the existing dispatch when there is no demonstrated benefit.
    tail_ok=all(policy_arm_ok(c['arms']['candidate-tail16'],chosen) for c in [*timing_rows,*report['tail_stress']])
    tail_gains=[paired_gain(c['arms']['candidate-tail16'],c['arms']['candidate'],'full_ms') for c in timing_rows if c['case_id'] in groups['hybrid_no_repair']]
    vcounts={k:sum(not passes_comparison(r) for r in v) for k,v in comparisons.items()}
    changed_tail=sum(c['arms']['candidate']['steps']!=c['arms']['candidate-tail16']['steps'] for c in timing_rows)
    use_tail=bool(tail_ok and changed_tail and vcounts['candidate-tail16']<vcounts['candidate'] and tail_gains and all(g is not None for g in tail_gains))
    final_name='candidate-tail16' if use_tail else 'candidate';min_chunk=TAIL_MIN if use_tail else 0
    report['tail_selection']=dict(min_chunk=min_chunk,changed_timing_cases=changed_tail,exact=tail_ok,
        case_gate_failures=vcounts,median_gain_vs_candidate_ms=median(tail_gains) if tail_gains and all(g is not None for g in tail_gains) else None,
        paired_cases=comparisons,stress_ablation_cases=[p['case_id'] for p in small])
    # Recovery-heavy cases have no tiny tails in the pinned measured plan.
    # Verify before reusing those timings for a tail-selected policy.
    heavy=[c for c in report['recovery_cases'] if c['case_id'] in groups['repair']]
    if use_tail and any(s['mode']=='hybrid' and s['chunk']<TAIL_MIN for c in heavy for s in c['arms'][candidate]['steps']):
        raise ValueError('Tiny-tail affects a repair-heavy case; require matched candidate-tail remeasurement')
    heavy_comparisons=[comparison(c,candidate,cal) for c in heavy]
    target_comparisons=heavy_comparisons+comparisons[final_name]
    legacy_name='legacy-'+chosen
    stress_exact=all(policy_arm_ok(c['arms'][candidate],chosen) for c in stress_rows)
    if use_tail:stress_exact &= all(policy_arm_ok(c['arms']['candidate-tail16'],chosen) for c in report['tail_stress'])
    checks=dict(complete=len(report['historical'])==2 and len(report['recovery_cases'])==27 and len(timing_rows)==12 and len(report['tail_stress'])==len(small),
        historical_reproduced=report['historical_reproduction']['reproduced'],
        stress_raw_failures_reproduced=report['stress_reproduction']['reproduced'],
        historical_exact=all(policy_arm_ok(c['arms'][candidate],chosen) and policy_arm_ok(c['arms'][legacy_name],chosen) for c in report['historical']),
        stress_exact=stress_exact,forced_stress_coverage=base_cov['passed'],
        recovery_exact=all(policy_arm_ok(c['arms'][candidate],chosen) for c in heavy),
        guarded_controls_exact=all(policy_arm_ok(c['arms']['separate-positive'],'serial') for c in [*rows,*report['tail_stress']]),
        timing_exact=all(policy_arm_ok(c['arms'][final_name],chosen) and policy_arm_ok(c['arms']['separate-positive'],'serial') for c in timing_rows),
        accelerated_recovery=selection['accelerated'],calibration_passed=cal['passed'],
        fallback_gate=all(passes_comparison(c) for c in target_comparisons if not c['hybrid']),
        hybrid_latency_gate=all(passes_comparison(c) for c in target_comparisons if c['hybrid']))
    ready=all(checks.values())
    report['targeted_summary']=dict(checks=checks,failed_checks=[k for k,v in checks.items() if not v],
        selected_recovery=chosen,min_chunk=min_chunk,forced_stress_coverage=base_cov,paired_cases=target_comparisons,
        ready_for_full_qualification=ready,scheduler_authorized=False)
    write_json(args.out,report)
    print('TARGETED',json.dumps(report['targeted_summary']['checks']),flush=True)
    if not ready or args.target_only:
        report['summary']=dict(ready_for_scheduler_pilot=False,scheduler_authorized=False,
            decision='TARGETED PASS: full qualification not run' if ready else 'NO-GO: targeted repair/latency gate failed',
            failed_checks=report['targeted_summary']['failed_checks']);return
    # Only a strictly passing, frozen targeted candidate can incur the full
    # 98-case test. Keep both controls and the same original thresholds.
    report['phase']='full-confirmation';add_oracles(probe,full,oracle)
    for p in full:run_item(probe,p,{**controls(),'candidate':variant(chosen,min_chunk=min_chunk)},oracle,args,report,'full_cases')
    result=full_gate(report['full_cases'],report['case_ids'],chosen,cal)
    result['decision']='GO: opt-in scheduler pilot' if result['ready_for_scheduler_pilot'] else 'NO-GO: full qualification failed'
    result['failed_checks']=[k for k,v in result['checks'].items() if not v]
    report['summary']=result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('public-inputs.json'));p.add_argument('--canary',type=Path,default=Path('public-oracle.json'))
    for k in ('qualify','prior-pilot','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmups',type=int,default=1)
    p.add_argument('--reference-mib',type=float,default=128.);p.add_argument('--target-only',action='store_true')
    args=p.parse_args()
    if (args.out.exists() or args.out.resolve().parent!=Path('results').resolve() or
        not args.out.name.startswith('phase_f3r_recovery_qualify') or args.out.suffix!='.json' or
        args.repeats<3 or args.warmups<1 or not math.isfinite(args.reference_mib) or args.reference_mib<0):
        p.error('Use unique results/phase_f3r_recovery_qualify*.json, >=3 trials, >=1 warmup')
    fp=dict(inputs_sha256=sha256(args.inputs),canary_sha256=sha256(args.canary))
    prior=read_json(args.qualify);pilot=read_json(args.prior_pilot);cal=prior.get('calibration',{})
    digest=hashlib.sha256(json.dumps(cal,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if not (prior.get('stage')=='qualify' and prior.get('complete') and prior.get('canary_exact') and prior.get('fingerprints')==fp
            and pilot.get('stage')=='validation' and pilot.get('complete') and pilot.get('canary_exact') and pilot.get('fingerprints')==fp
            and prior['prior_pilot_sha256']==sha256(args.prior_pilot) and pilot['environment']==prior['environment']
            and prior['calibration_sha256']==digest and cal.get('passed') and prior['settings']['margin']==LIMIT
            and prior['settings']['block_alignment']==BLOCK and prior['settings']['reference_mib']==args.reference_mib
            and prior['stress_seeds']==list(STRESS_SEEDS) and all(prior['summary']['checks'][k] for k in
            ('complete','historical_reproduced','historical_exact','numerical_exact','alignment_ok','coverage_ok','stress_coverage','zero_shortcut_not_disproved','finite_margin_audit'))):
        p.error('Need complete hash-matched F.3R.6 numerical qualification and prior pilot, unchanged calibration/guard/budget')
    target_groups(prior)
    report=dict(stage='recovery-qualify',complete=False,canary_exact=False,scheduler_authorized=False,fingerprints=fp,
        qualify_sha256=sha256(args.qualify),prior_pilot_sha256=sha256(args.prior_pilot),calibration=cal,
        calibration_sha256=digest,settings=dict(repeats=args.repeats,timing_repeats=7,warmups=args.warmups,
          reference_mib=args.reference_mib,margin=LIMIT,block_alignment=BLOCK,tail_min=TAIL_MIN,target_only=args.target_only))
    write_json(args.out,report)
    try:
        import torch
        from tests.oracle import oracle_generate
        ctx,env=load_pinned(args);report['environment']=env
        if env!=prior['environment']:raise RuntimeError('Pinned F.3R.6 environment changed')
        c=read_json(args.canary)
        assert oracle_generate(ctx,c['request']['prompt_ids'],c['request']['output_tokens'])==c['expected_token_ids']
        report['canary_exact']=True
        inputs=read_json(args.inputs)
        with torch.inference_mode():run_targeted(RecoveryProbe(ctx,inputs),inputs,args,report,prior,pilot)
        report['complete']=True;report['phase']='finished';write_json(args.out,report)
        print('RECOVERY QUALIFICATION',report['summary']['decision'],flush=True)
    except Exception as exc:
        report['complete']=False;report['error']=dict(message=repr(exc),traceback=traceback.format_exc());write_json(args.out,report);raise


if __name__=='__main__':main()
