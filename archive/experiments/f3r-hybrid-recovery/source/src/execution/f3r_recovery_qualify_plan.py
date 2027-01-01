"""Frozen F.3R.7 targeted selection, actual paired timing and evidence gates."""
from dataclasses import replace
from math import isfinite
from statistics import median

from src.execution.f3r_qualify_plan import aligned_dispatch, compare_case, METRICS
from src.execution.f3r_tie_plan import paired_gain, valid_arm

BASE = 'adaptive-positive'
POLICIES = ('serial-opt', 'block-all', 'block-strict')
TAIL_MIN = 16


def tail_dispatch(batch, remaining, old, requested, min_chunk=0):
    d=aligned_dispatch(batch,remaining,old,requested)
    if d.mode=='hybrid' and d.chunk<min_chunk:
        return replace(d,mode='separate',reason='tiny-tail')
    return d


def target_groups(prior):
    """Select diagnostic cases from completed prior evidence, never at runtime."""
    full=prior['cases']; paired={c['case_id']:c for c in prior['summary']['paired_cases']}
    if len(full)!=98 or len(paired)!=98 or len(prior['stress_cases'])!=17:
        raise ValueError('Expected completed F.3R.6 98/17 evidence')
    repair=[c['case_id'] for c in full if c['arms'][BASE]['stats']['repairs']]
    fallback=[k for k,c in paired.items() if not c['hybrid'] and (c['violations'] or not c['fallback_equivalent'])]
    tail=[k for k,c in paired.items() if c['hybrid'] and c['violations'] and k not in repair]
    groups=dict(historical=[c['case_id'] for c in prior['historical']],repair=repair,
                stress=[c['case_id'] for c in prior['stress_cases']],fallback=fallback,hybrid_no_repair=tail)
    counts={k:len(v) for k,v in groups.items()}
    if counts!=dict(historical=2,repair=10,stress=17,fallback=7,hybrid_no_repair=5):
        raise ValueError(f'Unexpected F.3R.6 targeted cohort: {counts}')
    if len({i for g in groups.values() for i in g})!=41:
        raise ValueError('Duplicate target case')
    return groups


def policy_arm_ok(a,policy):
    """No approval from oracle agreement alone: audit every actual repair.

    All timing trials must have exactly the repair identity/result sequence
    of the offline audit. No oracle result chooses a runtime branch.
    """
    if not valid_arm(a,blocks=policy in ('block-all','block-strict')):
        return False
    if not a.get('alignment_ok') or a.get('margin_audit',{}).get('zero_flips')!=0 or a.get('margin_audit',{}).get('nonfinite')!=0:
        return False
    stats=a.get('stats',{}); events=a.get('events',[])
    signatures=stats.get('repair_signatures')
    if signatures is None or len(signatures)!=len(events) or stats.get('repairs')!=len(events):
        return False
    if not a.get('trials') or any(t.get('stats',{}).get('repair_signatures')!=signatures for t in a['trials']):
        return False
    if policy=='serial-opt':
        for e in events:
            audit=e.get('canonical_audit',{})
            if not all(audit.get(k) for k in ('prefix_exact','prediction_exact','kv_bitwise','finite')):
                return False
    return True


def gain(a,b,metric='full_ms'):
    return paired_gain(a,b,metric)


def select_recovery(rows,repair_ids):
    """Select exact accelerated recovery on the 10 actual heavy cases.

    Require complete historical/stress qualification, strict independent
    audits, actual use of optimization, reduced aggregate measured guard
    cost AND median paired trajectory improvement. Tail gate is separate.
    """
    results={}; heavy=[c for c in rows if c['case_id'] in set(repair_ids)]
    baseline_ok=bool(rows) and all(policy_arm_ok(c['arms'].get(BASE,{}),'serial') for c in rows)
    for policy in POLICIES:
        name='adaptive-'+policy
        exact=baseline_ok and all(policy_arm_ok(c['arms'].get(name,{}),policy) for c in rows)
        gain_rows=[gain(c['arms'].get(name,{}),c['arms'].get(BASE,{})) for c in heavy]
        available=bool(gain_rows and all(x is not None for x in gain_rows))
        def work(arm):
            values=[c['arms'].get(arm,{}).get('timing',{}).get('median_guard_work_ms') for c in heavy]
            return sum(values) if values and all(isinstance(v,(int,float)) and isfinite(v) for v in values) else None
        before,after=work(BASE),work(name)
        accepts=sum(c['arms'].get(name,{}).get('stats',{}).get('block_accepts',0) for c in heavy)
        optimized=sum(c['arms'].get(name,{}).get('stats',{}).get('deferred_history_rows',0)+
                      c['arms'].get(name,{}).get('stats',{}).get('skipped_prefill_heads',0) for c in heavy)
        used=accepts>0 if policy.startswith('block-') else optimized>0
        g=median(gain_rows) if available else None
        eligible=bool(exact and len(heavy)==len(repair_ids) and used and g is not None and g>0 and before is not None and after is not None and after<before)
        results[policy]=dict(exact=bool(exact),eligible=eligible,actual_block_accepts=accepts,actual_optimized_rows=optimized,
            median_gain_vs_serial_ms=g,baseline_guard_ms=before,candidate_guard_ms=after,
            saved_guard_ms=before-after if before is not None and after is not None else None)
    candidates=[k for k,v in results.items() if v['eligible']]
    choice=max(candidates,key=lambda k:results[k]['saved_guard_ms']) if candidates else 'serial'
    return dict(selected=choice,accelerated=bool(candidates),baseline_exact=baseline_ok,policies=results)


def comparison(case,candidate,calibration):
    """Use the original locked F.3R.6 tolerance and both real controls."""
    row=dict(case,arms={**case['arms'],BASE:case['arms'][candidate]})
    return compare_case(row,calibration)


def passes_comparison(c):
    return not c['violations'] and c['fallback_equivalent']


def stress_coverage(cases,mining,name):
    """Forced exposure lane: never count a skipped tiny tail as exposed."""
    records=[]
    for m in mining:
        rows=[c for c in cases if c['seed']==m['seed']]
        expected={p['case_id'] for p in m['plans']}
        targets={(t['request_id'],t['offset']) for t in m['targets']}
        seen={tuple(k) for c in rows for k in c['arms'][name]['margin_audit']['exposed_mined_keys']
              if k[0]==c['request_id'] and c['arms'][name]['hybrid_steps']}
        records.append(dict(seed=m['seed'],targets=len(targets),exposed=len(targets&seen),
            missing=sorted(targets-seen),complete=len(rows)==len(expected) and {c['case_id'] for c in rows}==expected))
    return dict(records=records,passed=bool(records and all(r['complete'] and not r['missing'] for r in records)))


def full_gate(cases,expected,policy,calibration):
    complete=len(cases)==len(expected)==98 and {c['case_id'] for c in cases}==set(expected) and all(c['complete'] for c in cases)
    rows=[comparison(c,'candidate',calibration) for c in cases]
    gains=[r['gains']['separate-raw']['full_ms'] for r in rows]
    med=median(gains) if gains and all(x is not None for x in gains) else None
    active=[c for c in cases if c['arms']['candidate']['hybrid_steps']]
    coverage=dict(batches=sorted({s['batch'] for c in active for s in c['arms']['candidate']['steps'] if s['mode']=='hybrid'}),
        consecutive=sorted({c['batch'] for c in active if c['context']=='consecutive-64' and c['arms']['candidate']['max_consecutive']>=8}),
        prefix_hits=sum(c['donor_id'] is not None for c in active))
    fallback=[r for r in rows if not r['hybrid']];hybrid=[r for r in rows if r['hybrid']]
    checks=dict(complete=complete,exact=all(policy_arm_ok(c['arms']['candidate'],policy) and policy_arm_ok(c['arms']['separate-positive'],'serial') for c in cases),
        coverage=coverage['batches']==coverage['consecutive']==list(range(1,8)) and coverage['prefix_hits']>0,
        median_gain_ok=med is not None and med>=15.,fallback_gate=bool(fallback) and all(passes_comparison(r) for r in fallback),
        hybrid_latency_gate=bool(hybrid) and all(passes_comparison(r) for r in hybrid),calibration_passed=calibration['passed'])
    return dict(checks=checks,median_gain_ms=med,coverage=coverage,paired_cases=rows,
                ready_for_scheduler_pilot=all(checks.values()),scheduler_authorized=False)
