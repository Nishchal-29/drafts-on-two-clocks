"""Fail-closed F.5 probe and independent benchmark selection rules (CPU-only)."""
from math import isfinite
from statistics import median
from src.execution.cold_sdpa import ARMS,ORIGINAL,EXPAND,REPEAT
from src.execution.f41_policy import TIE_TARGETS,STRESS_SEEDS,percentile
from src.execution.phase_f_config import FROZEN

CHUNKS=(16,32,64,128,192,256,512)
LOGITS='phase-f1-logits'
COLD='phase-f5-cold-sdpa'
COMBINED='phase-f5-combined'
MIN_COLD_GAIN_MS=7.
MEMORY_ALLOWANCE_MIB=32.


def target_cases():
    out={'s0':[(15,11)]}
    for seed,targets in TIE_TARGETS.items():
        for rid,off,tok in targets: out.setdefault(f'{seed}:{rid}',[]).append((off,tok))
    return out


def schedule(length, cap):
    if length<1 or cap not in (128,256,512): raise ValueError('invalid schedule')
    return [min(cap,length-i) for i in range(0,length,cap)]


def probe_summary(report):
    targets=target_cases(); numeric=report.get('numerical',[]); timing=report.get('timing',[])
    diag=report.get('profiles',[]); repeats=report.get('settings',{}).get('repeats',0)
    # A completed negative result remains usable by the independent logits track.
    n_ok=(len(numeric)==len(targets) and {r['request_id'] for r in numeric}==set(targets) and
          all(set(r.get('arms',{}))==set(ARMS) for r in numeric))
    t_ok=(len(timing)==len(CHUNKS)*2 and {(r['chunk'],r['final']) for r in timing}=={(q,f) for q in CHUNKS for f in (False,True)} and
          all(set(r.get('arms',{}))==set(ARMS) for r in timing))
    profile_keys={(128,True),(512,True),(128,False),(512,False)}
    d_ok=(len(diag)==len(profile_keys)*len(ARMS) and {(r['chunk'],r['final'],r['arm']) for r in diag}=={(q,f,a) for q,f in profile_keys for a in ARMS})
    def good_samples(arm):
        return (arm.get('complete') and len(arm.get('wall_ms',[]))==repeats>=7 and
                all(isinstance(v,(int,float)) and isfinite(v) and v>0 for v in arm['wall_ms']) and
                len(arm.get('predictions',[]))==repeats)
    complete=bool(n_ok and t_ok and d_ok and repeats>=7 and report.get('pinned_canary_exact') and report.get('warmup_complete'))
    by_num={r['request_id']:r for r in numeric}; by_time={(r['chunk'],r['final']):r for r in timing}
    by_diag={(r['chunk'],r['final'],r['arm']):r for r in diag}
    layers=report.get('settings',{}).get('layers',28)
    def numeric_arm(arm):
        count=0; exposure=0; exact=True
        for rid,ts in targets.items():
            row=by_num.get(rid,{}); rec=row.get('arms',{}).get(arm,{})
            ids=rec.get('token_ids',[]); oracle=row.get('oracle',[]); q=row.get('first_chunk',0)
            exact &= bool(rec.get('complete') and rec.get('exact') and rec.get('finite_kv') and rec.get('ownership_ok') and ids==oracle and q>0 and
                          rec.get('changed_calls')==(layers if q>1 and arm!=ORIGINAL else 0))
            exposure+=int(q>1 and rec.get('changed_calls')==layers)
            for off,tok in ts:
                if off<len(ids) and off<len(oracle) and ids[off]==oracle[off]==tok: count+=1
                else: exact=False
        return bool(exact),count,exposure
    baseline_exact,base_offsets,_=numeric_arm(ORIGINAL)
    screens=[]
    for arm in ARMS[1:]:
        exact,covered,exposed=numeric_arm(arm)
        gains=[]; parity=True; measurements=True
        for q in CHUNKS:
            for final in (False,True):
                row=by_time.get((q,final),{}).get('arms',{}); a,b=row.get(ORIGINAL,{}),row.get(arm,{})
                if not good_samples(a) or not good_samples(b): measurements=False; continue
                p=a['predictions']+b['predictions']; parity &= all(x==p[0] for x in p)
                gain=median(x-y for x,y in zip(a['wall_ms'],b['wall_ms']))
                gains.append(dict(chunk=q,final=final,gain_ms=gain,min_gain_ms=min(x-y for x,y in zip(a['wall_ms'],b['wall_ms']))))
        key=[g['gain_ms'] for g in gains if g['chunk']==128]
        backends=[by_diag.get((q,f,arm),{}) for q,f in profile_keys]
        backend_ok=all(d.get('complete') and d.get('backend')=='memory-efficient' and d.get('changed_calls')==layers for d in backends)
        original_backend_ok=all(by_diag.get((q,f,ORIGINAL),{}).get('complete') and by_diag[q,f,ORIGINAL].get('backend')=='math' for q,f in profile_keys)
        # Both hot C=128 forms must meet the lower end of the 7–15 ms goal.
        speed=bool(len(key)==2 and min(key)>=MIN_COLD_GAIN_MS)
        # The explicit-mask arm is a diagnostic control, not a causal-arm
        # promotion candidate in this stage.
        eligible=bool(arm in (EXPAND,REPEAT) and complete and baseline_exact and exact and measurements and parity and backend_ok and original_backend_ok and speed and exposed>0)
        screens.append(dict(arm=arm,exact=exact,offsets_exact=covered,offsets_required=19,exposed_requests=exposed,
            timing_complete=measurements,endpoint_parity=bool(parity),backend_ok=backend_ok,original_backend_ok=original_backend_ok,
            gains=gains,speed_gate=speed,eligible=eligible,minimum_c128_gain_ms=min(key) if key else None))
    eligible=[r for r in screens if r['eligible']]
    # Fastest conservative C128 win; tie break on stable declared arm order.
    winner=max(eligible,key=lambda r:r['minimum_c128_gain_ms'])['arm'] if eligible else None
    return dict(complete=complete,numerical_complete=bool(n_ok),timing_complete=bool(t_ok),profiles_complete=bool(d_ok),
                baseline_exact=baseline_exact,baseline_offsets_exact=base_offsets,screens=screens,selected_cold_arm=winner,
                logits_track_required=True,scheduler_authorized=False,
                decision='f5-four-way-qualification' if winner else 'f5-logits-only-qualification' if complete else 'blocked-incomplete')


def variants_for(summary):
    if not summary.get('complete'): raise ValueError('Incomplete F.5.0 report')
    return (FROZEN,LOGITS,COLD,COMBINED) if summary.get('selected_cold_arm') else (FROZEN,LOGITS)


def calibration(pairs, count):
    """Lock empirical p95(A/A absolute gap) before any candidate replay.

    Reject unstable paired median or excessive paired spread; do not silently
    inflate the tolerance to absorb regressions.
    """
    out={}; complete=set(pairs)=={'burst','pressure','cold-no-prefix'} and count>=5
    for label,rs in pairs.items():
        complete &= len(rs)==count and all(v['a']['exact'] and v['b']['exact'] for v in rs)
        for key in ('p95_ttft_ms','makespan_ms','p95_worst_gap_ms'):
            if key=='p95_worst_gap_ms' and label!='pressure': continue
            vals=[(v['a']['metrics'].get(key),v['b']['metrics'].get(key)) for v in rs]
            if not vals or any(x is None or y is None or not isfinite(x) or not isfinite(y) for x,y in vals): complete=False; continue
            m=median((x+y)/2 for x,y in vals); diff=abs(median(x-y for x,y in vals)); p95=percentile([abs(x-y) for x,y in vals])
            limit=max(5.,.015*m); stable=diff<=limit and p95<=max(10.,.05*m)
            out[f'{label}:{key}']=dict(baseline_ms=m,median_abs_bias_ms=diff,p95_absolute_difference_ms=p95,
                band_ms=max(5.,min(p95,limit)),stable=stable)
    return dict(complete=bool(complete),passed=bool(complete and len(out)==7 and all(v['stable'] for v in out.values())),metrics=out)


def qualification_summary(report):
    groups=report.get('workloads',{}); expected=report.get('expected_trials',{}); names=report.get('variants',[])
    cal=report.get('calibration',{}); complete=bool(expected and set(groups)==set(expected) and names and all(
        set(groups[label])==set(names) and all(len(groups[label][v])==expected[label] for v in names) for label in expected))
    exact={v:bool(complete and all(all(t['exact'] for t in groups[label][v]) for label in expected)) for v in names}
    screens=[]
    for v in names:
        if v==FROZEN: continue
        comparisons=[]; wins=[]; nonregression=True
        if complete and cal.get('passed') and exact.get(FROZEN) and exact.get(v):
            for label,by_variant in groups.items():
                if label in ('canary','burst-prefix-boundary'): continue
                a,b=by_variant[FROZEN],by_variant[v]
                family='pressure' if label.startswith('pressure') else 'cold-no-prefix' if label=='cold-no-prefix' else 'burst'
                for key in ('p95_ttft_ms','makespan_ms','p95_worst_gap_ms'):
                    if key=='p95_worst_gap_ms' and family!='pressure': continue
                    vals=[(x['metrics'][key],y['metrics'][key]) for x,y in zip(a,b)]
                    if any(x is None or y is None for x,y in vals): nonregression=False; continue
                    base=median(x for x,y in vals); gain=median(x-y for x,y in vals)
                    band=cal['metrics'][f'{family}:{key}']['band_ms']
                    # Single held-out replays primarily test exactness. Preserve
                    # the historical 3% material-regression ceiling for them.
                    if '-seed' in label: band=max(band,.03*base)
                    passed=gain>=-band
                    nonregression &= passed
                    comparisons.append(dict(workload=label,metric=key,baseline_ms=base,gain_ms=gain,band_ms=band,passed=passed))
                    if label in ('burst','pressure','cold-no-prefix') and gain>=max(band,.05*base) and key!='makespan_ms': wins.append(f'{label}:{key}')
                peak=max(t['metrics']['peak_allocated_mib'] for t in b)-max(t['metrics']['peak_allocated_mib'] for t in a)
                nonregression &= peak<=MEMORY_ALLOWANCE_MIB
                comparisons.append(dict(workload=label,metric='peak_allocated_mib',delta_mib=peak,passed=peak<=MEMORY_ALLOWANCE_MIB))
        else: nonregression=False
        # Require actual cold exposure in the cold-rich benchmark for cold arms.
        exposure=sum(t.get('cold_changed_prefills',0) for t in groups.get('cold-no-prefix',{}).get(v,[]))
        ok=bool(complete and cal.get('passed') and exact.get(FROZEN) and exact.get(v) and report.get('oracle_ties_exact') and
                nonregression and wins and (v not in (COLD,COMBINED) or exposure>0))
        screens.append(dict(variant=v,exact=exact.get(v,False),nonregression=bool(nonregression),primary_wins=wins,
                            cold_changed_prefills=exposure,comparisons=comparisons,eligible=ok))
    return dict(complete=complete,baseline_exact=exact.get(FROZEN,False),screens=screens,
        logits_eligible=any(s['variant']==LOGITS and s['eligible'] for s in screens),
        eligible_variants=[s['variant'] for s in screens if s['eligible']],auto_promoted=False,
        decision='review-qualified-variants' if any(s['eligible'] for s in screens) else 'retain-frozen-baseline')
