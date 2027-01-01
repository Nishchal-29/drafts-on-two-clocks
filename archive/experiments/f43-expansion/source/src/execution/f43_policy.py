"""F.4.3.0: offline expansion feasibility; never dispatch or change D.4.3.

The relaxed deadline is a *review scenario*, not an implicit authorization
to trade decode latency for TTFT. Only measured, final, whole-tail merges
are candidates; contraction and speculative recovery are deliberately absent.
"""
from math import isfinite
from statistics import median
from src.execution.f41_policy import STRESS_SEEDS, TIE_TARGETS, percentile

CHUNKS = (128, 192, 240, 256, 272, 320, 384, 448, 496, 512)
CONTEXTS = (0, 16, 128, 256, 512)
MAX_PROMPT = 768
SAFETY_MS = 5.0
TARGET_GAIN = .05
MEMORY_ALLOWANCE_MIB = 32.0


def curve_shapes():
    # Permit the intermediate probe's extra final token within the public
    # 768-token prompt envelope. Include the exact second Burst chunk.
    shapes = {(old, q, final) for old in CONTEXTS for q in CHUNKS
              for final in (False, True) if old+q+int(not final)<=MAX_PROMPT}
    shapes.add((272, 240, True))
    return sorted(shapes)


def chunks(n, cap):
    if n<=0 or cap<=0 or cap%16:
        raise ValueError("positive prompt and aligned intermediate cap required")
    return [min(cap, n-start) for start in range(0, n, cap)]


def schedule(n, *, old=0, cap=256):
    return chunks(n-old, cap)


def historical_slot_audit(audit, inputs, max_active=8):
    """Infer FIFO readmissions from the saved exact trace and last commits.

    The inference is valid only when all requests arrived before the first
    release, initial slots were filled, and the observed pending count drops
    to zero. It is observed baseline evidence, not a counterfactual replay.
    """
    burst = inputs['burst']
    order = [r['request_id'] for _,r in sorted(enumerate(burst),key=lambda t:(t[1]['arrival_ms'],t[0]))]
    trials=[]
    for t in audit['audit']['burst']:
        result=t['result']; commits=result['commit_ms']; rows=t['stats']['f41_prefill_rows']
        releases=sorted(order,key=lambda rid:commits[rid][-1])
        waiting=order[max_active:]
        supported=bool(t.get('exact') and waiting and
            max(result['scheduled_arrival_ms'].values())<=commits[releases[0]][-1] and
            any(r['waiting']==len(waiting) and r['admitted_prefills']+r['active_at_start']==max_active for r in rows) and
            not t['stats'].get('priority_admissions') and not t['stats'].get('protected_admissions') and
            any(r['first']['request_id']==waiting[-1] and r['waiting']==0 for r in rows))
        pairs=[dict(released=rid, admitted=dest, release_ms=commits[rid][-1],
                    admitted_first_prefill_step=next((r['step'] for r in rows if r['first']['request_id']==dest),None))
               for rid,dest in zip(releases,waiting)] if supported else []
        opportunities=[]
        by_id={r['request_id']:r for r in burst}
        for row in rows:
            p=row['first']; rid=p['request_id']; remaining=len(by_id[rid]['prompt_ids'])-p['old_length']
            if (1<=row['active_at_start']<=2 and not row['speculative'] and not row['recheck'] and
                p['chunk']==256 and 256<remaining<=512):
                opportunities.append(dict(request_id=rid, step=row['step'], active_decode=row['active_at_start'],
                    old_length=p['old_length'], remaining=remaining, baseline_chunks=chunks(remaining,256),
                    estimated_age_before_prefill_ms=max(0.,row['oldest_emit_age_ms']-row['first_ms']),
                    release_rank=releases.index(rid)+1, releases_slot_for=next((p['admitted'] for p in pairs if p['released']==rid),None)))
        target=max(order,key=lambda rid:commits[rid][0]-result['scheduled_arrival_ms'][rid])
        trials.append(dict(supported=supported, release_order=releases, readmission_pairs=pairs,
            p95_ttft_request=target, direct_release_for_p95=next((p['released'] for p in pairs if p['admitted']==target),None),
            opportunities=opportunities, p95_ttft_ms=t['metrics']['p95_ttft_ms']))
    pressure_low_expansions=sum(1 for t in audit['audit']['pressure'] for row in t['stats']['f41_prefill_rows']
         if 1<=row['active_at_start']<=2 and row['first']['chunk']>=256)
    return dict(trials=trials, pressure_low_load_long_chunks=pressure_low_expansions,
                note='FIFO release attribution is historical only; earlier readmissions may alter the later trace.')


def predicted_gap_ms(prefill_ms, decode_ms, prefix_ms, age_ms=0.):
    values=(prefill_ms,decode_ms,prefix_ms,age_ms)
    if not all(isinstance(v,(int,float)) and isfinite(v) and v>=0 for v in values):
        return None
    return sum(values)+SAFETY_MS


def numeric_plans(by_id):
    """Real prompts, no fixture IDs in dispatch. Cover all 18 frozen offsets."""
    plans=[]
    for rid in ('b1','b2'):
        n=len(by_id[rid]['prompt_ids'])
        if n!=512: raise ValueError('Burst merge shape changed')
        plans.append(dict(case_id=f'burst-{rid}-merge',request_id=rid,old=16,source='trace',
                          before_step=2 if rid=='b1' else 4,control=[256,240],expanded=[496],targets=[]))
        plans.append(dict(case_id=f'cold-{rid}-512',request_id=rid,old=0,source='cold',
                          control=[256,256],expanded=[512],targets=[]))
    plans.append(dict(case_id='s0',request_id='s0',old=0,source='cold',control=[128],expanded=[128],
                      targets=[dict(offset=15,expected=11)]))
    for seed in STRESS_SEEDS:
        for rid in dict.fromkeys(r for r,_,_ in TIE_TARGETS[seed]):
            key=f'{seed}:{rid}'; n=len(by_id[key]['prompt_ids'])
            # 128-token pristine boundary control vs the standalone 512 cap.
            # <=256 rows are diagnostics, not active expansion opportunities.
            plans.append(dict(case_id=f'tie-{key}',request_id=key,old=0,source='cold',
                control=chunks(n,128),baseline_active=chunks(n,256),expanded=chunks(n,512),
                targets=[dict(offset=o,expected=tok) for r,o,tok in TIE_TARGETS[seed] if r==rid]))
    return plans


def summarize(report):
    """Fail closed; raw microbenchmark savings are not an end-to-end TTFT gain."""
    settings=report.get('settings',{}); repeats=settings.get('repeats',0)
    curve=report.get('curve',[]); numerical=report.get('numerical',[]); merges=report.get('merges',[])
    def samples_ok(values):
        return len(values)==repeats and all(isinstance(v,(int,float)) and isfinite(v) and v>0 for v in values)
    def latency_ok(row):
        return samples_ok(row.get('wall_ms',[])) and samples_ok(row.get('cuda_ms',[])) and len(row.get('peak_mib',[]))==repeats and all(isfinite(x) and x>=0 for x in row['peak_mib'])
    curve_ok=(repeats>=5 and len(curve)==len(curve_shapes()) and
        {(r['context'],r['chunk'],r['final']) for r in curve}==set(curve_shapes()) and all(latency_ok(r) for r in curve))
    expected=set(settings.get('numerical_case_ids',[]))
    required_ids={'burst-b1-merge','burst-b2-merge','cold-b1-512','cold-b2-512','s0'} | {
        f'tie-{seed}:{rid}' for seed,ts in TIE_TARGETS.items() for rid,_,_ in ts}
    numeric_ok=bool(expected==required_ids and len(numerical)==len(expected) and {r['case_id'] for r in numerical}==expected)
    exact=numeric_ok and all(r.get('all_exact') and r.get('prefix_unchanged') and r.get('finite_kv') and r.get('ownership_ok')
        for r in numerical)
    changed_merges={r['case_id'] for r in numerical if r.get('changed_schedule') and r.get('actual_expansion') and
        r.get('arms',{}).get('expanded',{}).get('chunks')==[496] and
        r.get('arms',{}).get('control',{}).get('chunks')==[256,240] and r.get('plan',{}).get('old')==16}
    actual_merge_coverage={'burst-b1-merge','burst-b2-merge'}<=changed_merges
    targets={(f'{seed}:{rid}',off,tok) for seed,ts in TIE_TARGETS.items() for rid,off,tok in ts}
    covered={(r['request_id'],t['offset'],t['expected']) for r in numerical for t in r.get('targets',[]) if t.get('exact')}
    target_ok=targets<=covered and ('s0',15,11) in covered
    merge_ok=(len(merges)==2 and {r['request_id'] for r in merges}=={'b1','b2'} and all(
        r.get('context')==16 and r.get('chunks')=={'split':[256,240],'merged':[496]} and
        set(r['arms'])=={'split','merged'} and all(latency_ok(v) and len(v.get('predictions',[]))==repeats for v in r['arms'].values())
        for r in merges))
    baseline=report.get('baseline',{})
    def baseline_row_ok(row,key):
        value=row.get('metrics',{}).get(key)
        return bool(row.get('exact') and isinstance(value,(int,float)) and isfinite(value) and value>0)
    baseline_ok=bool(set(baseline)=={'burst','pressure'} and all(
        len(baseline[family])==settings.get('baseline_trials',0)>=3 and all(baseline_row_ok(row,key) for row in baseline[family])
        for family,key in (('burst','p95_ttft_ms'),('pressure','p95_worst_gap_ms'))))
    diag=report.get('sdpa_diagnostic',[])
    diag_ok=bool(len(diag)==4 and {(r['context'],r['final']) for r in diag}=={(0,False),(16,False),(0,True),(16,True)}
                 and all(r.get('complete') and latency_ok(r.get('timing',{})) for r in diag))
    history=report.get('historical_slot_audit',{}).get('trials',[])
    hist_ok=bool(history and all(t.get('supported') for t in history))
    reserve=report.get('reserves',{}); q1=reserve.get('q1_ms'); prefix=reserve.get('prefix_ms')
    reserves_ok=all(isinstance(v,(float,int)) and isfinite(v) and v>0 for v in (q1,prefix))
    complete=bool(curve_ok and numeric_ok and merge_ok and baseline_ok and diag_ok and hist_ok and reserves_ok and
                 report.get('pinned_canary_exact') and report.get('discarded_warmup_complete'))
    result=dict(complete=complete,curve_complete=bool(curve_ok),numerical_complete=bool(numeric_ok),
                all_exact=bool(exact),mined_offsets_covered=len(targets&covered),mined_offsets_required=len(targets),
                s0_exact=('s0',15,11) in covered,sdpa_diagnostic_complete=diag_ok,actual_merge_coverage=actual_merge_coverage,
                scheduler_authorized=False, ready_for_scheduler_pilot=False)
    if not complete:
        return dict(result,decision='blocked-incomplete')
    diag_by_key={(r['context'],r['final']):r for r in diag}
    result['cold_sdpa_comparison']=[dict(final=final,
        cold_backend=diag_by_key[0,final]['backend'],cached_backend=diag_by_key[16,final]['backend'],
        cold_minus_cached_wall_ms=median(diag_by_key[0,final]['timing']['wall_ms'])-median(diag_by_key[16,final]['timing']['wall_ms']))
        for final in (False,True)]
    target_ms=TARGET_GAIN*median(r['metrics']['p95_ttft_ms'] for r in baseline['burst'])
    strict=median(r['metrics']['p95_worst_gap_ms'] for r in baseline['pressure'])
    low_load=settings.get('low_load_gap_ms')
    # A budget override is diagnostic only and not promoted automatically.
    details=[]
    numeric_by_id={r['case_id']:r for r in numerical}
    for row in merges:
        a,b=row['arms']['split'],row['arms']['merged']; gains=[x-y for x,y in zip(a['wall_ms'],b['wall_ms'])]
        zero_age=predicted_gap_ms(percentile(b['wall_ms']),q1,prefix)
        observed_age=max((o['estimated_age_before_prefill_ms'] for t in history for o in t['opportunities']
                          if o['request_id']==row['request_id']),default=None)
        est=predicted_gap_ms(percentile(b['wall_ms']),q1,prefix,observed_age)
        oracle=numeric_by_id.get(f"burst-{row['request_id']}-merge",{}).get('oracle',[])
        parity=bool(oracle and all(x==oracle[0] for x in a['predictions']+b['predictions']))
        gain=median(gains)
        mem=max(b['peak_mib'])-max(a['peak_mib'])
        direct=all(t['direct_release_for_p95']==row['request_id'] for t in history)
        earlier=all(any(o['request_id']==row['request_id'] and o['releases_slot_for'] for o in t['opportunities']) for t in history)
        # Historical earlier slot release is a plausible cascade, never proof.
        details.append(dict(request_id=row['request_id'],gain_ms=gain,min_paired_gain_ms=min(gains),
            max_incremental_peak_delta_mib=mem,micro_peak_exceeds_replay_allowance=mem>MEMORY_ALLOWANCE_MIB,
            endpoint_parity=parity,predicted_gap_at_zero_age_ms=zero_age,
            estimated_age_before_prefill_ms=observed_age,predicted_gap_at_historical_age_ms=est,
            strict_fits=est is not None and est<=strict,
            relaxed_fits=est is not None and low_load is not None and low_load>=strict and est<=low_load,
            direct_p95_release=direct,earlier_slot_release=earlier,
            worthwhile=gain>0 and min(gains)>0 and parity))
    raw=sum(d['gain_ms'] for d in details if d['worthwhile'])
    timed_parity=all(d['endpoint_parity'] for d in details)
    exact=bool(exact and actual_merge_coverage and timed_parity)
    feasible=[d for d in details if d['worthwhile'] and d['strict_fits']]
    relaxed=[d for d in details if d['worthwhile'] and d['relaxed_fits']]
    # An eliminated scheduling iteration could move slot release earlier; use
    # one observed Q1 interval per merge only as an optimistic screening
    # scenario, not a rigorous bound or a projected benchmark result.
    def potential(rows):
        return sum(d['gain_ms']+(q1 if d['earlier_slot_release'] else 0.) for d in rows)
    raw_strict=sum(d['gain_ms'] for d in feasible)
    strict_viable=bool(feasible and potential(feasible)>=target_ms)
    relaxed_viable=bool(relaxed and potential(relaxed)>=target_ms)
    review_viable=bool(any(d['worthwhile'] for d in details) and potential([d for d in details if d['worthwhile']])>=target_ms)
    result.update(all_exact=exact,timed_prediction_parity=timed_parity,target_ttft_gain_ms=target_ms,strict_gap_budget_ms=strict,low_load_gap_scenario_ms=low_load,
        merges=details,raw_compute_gain_ms=raw,strict_raw_compute_gain_ms=raw_strict,
        strict_optimistic_scenario_ms=potential(feasible),relaxed_optimistic_scenario_ms=potential(relaxed),
        strict_viable=bool(strict_viable),relaxed_scenario_viable=bool(relaxed_viable),
        unrestricted_optimistic_scenario_ms=potential([d for d in details if d['worthwhile']]),
        minimum_low_load_gap_ms=max(d['predicted_gap_at_zero_age_ms'] for d in details),
        minimum_low_load_gap_at_historical_age_ms=max((d['predicted_gap_at_historical_age_ms'] for d in details if d['predicted_gap_at_historical_age_ms'] is not None),default=None),
        review_low_load_budget=bool(exact and target_ok and not strict_viable and review_viable))
    if not exact or not target_ok:
        decision='f5-numerical-no-go'
    elif strict_viable:
        decision='f43-expand-pilot-strict'; result['ready_for_scheduler_pilot']=True
    elif review_viable:
        decision='review-low-load-budget'  # not a scheduler GO; needs explicit justified approval
    else:
        decision='f5-insufficient-upside'
    return dict(result,decision=decision)
