"""F.8 CPU-only shape qualification and end-to-end benchmark policy."""
from collections import Counter
from statistics import median

from phase_f6_policy import shape_name
from src.execution.f5r_policy import FAMILIES, exact_trial, metric_keys, quantile, valid_number
from src.execution.f5s_policy import FROZEN, case_labels
from src.execution.f7_policy import SELECTIVE

DIRECT='phase-f8-direct-slot'
DIRECT_A,DIRECT_B=DIRECT+'-a',DIRECT+'-b'
ARMS=(FROZEN,SELECTIVE,DIRECT_A,DIRECT_B)
MEMORY_VARIANTS=(FROZEN,SELECTIVE,DIRECT)
CRITICAL_SHAPES=((528,240,True),(16,256,False),(384,256,False))
PROBE_ARMS=('eager','dynamic','direct')
REQUIRED_CHECKS=('exact_token','exact_k','exact_v','neighbors_unchanged',
                 'logical_length','output_owned','output_survives_reuse')
MIN_GAIN_MS=3.
CRITICAL_GAIN_MS=6.
MEMORY_CAP_MIB=32.
TARGET_GAIN=.10
MAX_SLOTS=8
MAX_GRAPHS=24


def critical_plan(previous):
    """Use only the F.7 trace-derived large shapes, not workload-specific dispatch."""
    rows=previous['numerical'][SELECTIVE]['pressure']['audit']['prefills']
    observed=Counter((r['old'],r['chunk'],r['final']) for r in rows)
    if any(observed[k]<=0 for k in CRITICAL_SHAPES):
        raise ValueError('Critical shapes not exposed in validated F.7 Pressure trace')
    return dict(keys=[list(k) for k in CRITICAL_SHAPES],
                pressure_counts={shape_name(k):observed[k] for k in CRITICAL_SHAPES},
                slots=list(range(MAX_SLOTS)),max_graphs=MAX_GRAPHS)


def probe_order(i):
    # Six permutations, then repeat. Three trials are a Latin rotation;
    # use six by default to balance both position and adjacency.
    return list((('eager','dynamic','direct'),('dynamic','direct','eager'),
                 ('direct','eager','dynamic'),('direct','dynamic','eager'),
                 ('eager','direct','dynamic'),('dynamic','eager','direct'))[i%6])


def select_direct(probe,plan):
    """Qualify every captured slot; select positive, repeatable direct shapes.

    If all exact shapes miss 3 ms, keep only the best exact one as an
    explicitly exploratory E2E arm (never eligible for promotion). This
    prevents another microbenchmark-only run. Never select a drifting shape.
    """
    expected=[tuple(k) for k in plan['keys']]
    if len(probe)!=len(expected) or {tuple(r['key']) for r in probe}!=set(expected):
        raise ValueError('Incomplete F.8 shape probe')
    decisions=[]; chosen=[]
    for key in expected:
        r=next(x for x in probe if tuple(x['key'])==key)
        checks=r['checks']; trials=r['timings']
        if (len(checks)!=len(plan['slots']) or {c['slot'] for c in checks}!=set(plan['slots'])
                or len(trials)<3 or len({t['slot'] for t in trials})<3
                or any(t['slot'] not in plan['slots'] or t['order']!=probe_order(i)
                       for i,t in enumerate(trials))):
            raise ValueError('Incomplete per-slot probe or unbalanced timings')
        for trial in trials:
            if not all(valid_number(trial[a][m]) for a in PROBE_ARMS
                       for m in ('wall_ms','cuda_event_ms')):
                raise ValueError('Invalid triplet timing')
        exact={a:bool(all(all(c[a].get(k) is True for k in REQUIRED_CHECKS) for c in checks)
                and all(t[a]['token']==t['eager']['token'] for t in trials))
               for a in ('dynamic','direct')}
        gains=[t['eager']['wall_ms']-t['direct']['wall_ms'] for t in trials]
        event_gains=[t['eager']['cuda_event_ms']-t['direct']['cuda_event_ms'] for t in trials]
        dynamic_gains=[t['dynamic']['wall_ms']-t['direct']['wall_ms'] for t in trials]
        win=sum(g>0 for g in gains)
        qualified=bool(exact['direct'] and median(gains)>=MIN_GAIN_MS and
                       median(event_gains)>0 and 3*win>=2*len(trials))
        row=dict(key=list(key),exact=exact,qualified=qualified,selected=qualified,
                 median_gain_vs_eager_ms=median(gains),median_event_gain_vs_eager_ms=median(event_gains),
                 median_gain_vs_dynamic_ms=median(dynamic_gains),positive_pairs=win,trial_count=len(trials),
                 median_ms={a:median(t[a]['wall_ms'] for t in trials) for a in PROBE_ARMS},
                 event_median_ms={a:median(t[a]['cuda_event_ms'] for t in trials) for a in PROBE_ARMS},
                 critical_target_met=bool(key==CRITICAL_SHAPES[0] and qualified and median(gains)>=CRITICAL_GAIN_MS),
                 reason='qualified' if qualified else 'inexact' if not exact['direct'] else 'below-gain-gate')
        decisions.append(row)
        if qualified: chosen.append(list(key))
    mode='qualified' if chosen else 'no-exact-shapes'
    if not chosen:
        exact=[r for r in decisions if r['exact']['direct']]
        if exact:
            best=max(exact,key=lambda r:r['median_gain_vs_eager_ms'])
            best.update(selected=True,reason='exploratory-only')
            chosen=[best['key']]; mode='exploratory-only'
    return dict(keys=chosen,mode=mode,decisions=decisions,graph_count=len(chosen)*len(plan['slots']),
                critical_shape_qualified=any(r['critical_target_met'] for r in decisions))


def order_for_round(i):
    orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    return [ARMS[j] for j in orders[i%4]]


def numerical_gate(rows,refs,ties,selection):
    full=set(rows)==set(refs)==set(case_labels())
    failures=[label for label in case_labels() if not exact_trial(rows.get(label,{}),refs.get(label))
              or not rows.get(label,{}).get('audit',{}).get('complete')
              or not rows.get(label,{}).get('f8_checks')
              or not all(rows.get(label,{}).get('f8_checks',{}).values())]
    selected={tuple(k) for k in selection['keys']}
    hits=Counter()
    for row in rows.values():
        for e in row.get('stats',{}).get('f8_direct_graph_events',[]):
            hits[e['old'],e['chunk'],e['final']]+=1
    shaped=bool(selected and set(hits)==selected)
    tie_ok=len(ties)==20 and all(t.get('exact') for t in ties)
    return dict(passed=bool(full and not failures and tie_ok and shaped),full_matrix=full,
                passed_workloads=len(rows)-sum(k in rows for k in failures),failed_workloads=failures,
                tie_targets_exact=tie_ok,selected_shapes_exercised=shaped,direct_calls=sum(hits.values()),
                direct_shape_hits={shape_name(k):v for k,v in hits.items()})


def standalone_memory_summary(rows,refs):
    """True standalone arm peaks, not the previous one-sided reserved slack."""
    if set(rows)!=set(FAMILIES): return dict(complete=False,passed=False,comparisons=[])
    comparisons=[]; complete=True
    for family in FAMILIES:
        group=rows[family]
        if set(group)!=set(MEMORY_VARIANTS) or not all(exact_trial(group[v],refs[family]) for v in MEMORY_VARIANTS):
            complete=False; continue
        peaks={}
        for v in MEMORY_VARIANTS:
            row=group[v]
            a=(row.get('metrics') or {}).get('peak_allocated_mib')
            b=row.get('gpu_telemetry',{}).get('peak_reserved_mib')
            if not valid_number(a) or not valid_number(b):
                complete=False; break
            peaks[v]=dict(allocated_mib=a,reserved_mib=b)
        if len(peaks)!=3: continue
        for ref in (FROZEN,SELECTIVE):
            da=peaks[DIRECT]['allocated_mib']-peaks[ref]['allocated_mib']
            dr=peaks[DIRECT]['reserved_mib']-peaks[ref]['reserved_mib']
            comparisons.append(dict(workload=family,reference=ref,peaks=peaks,
                allocated_delta_mib=da,reserved_delta_mib=dr,
                allocated_passed=da<=MEMORY_CAP_MIB,reserved_passed=dr<=MEMORY_CAP_MIB,
                passed=max(da,dr)<=MEMORY_CAP_MIB))
    return dict(complete=complete and len(comparisons)==6,
                passed=complete and len(comparisons)==6 and all(c['passed'] for c in comparisons),
                comparisons=comparisons)


def benchmark_summary(rounds,refs,memory,qualification,selection):
    """Same-session measured comparisons even when A/A or memory fails."""
    from phase_f5s_benchmark import host_valid
    incomplete=dict(complete=False,decision='incomplete-benchmark',auto_promoted=False,qualified=False)
    if set(rounds)!=set(FAMILIES) or len({len(v) for v in rounds.values()})!=1: return incomplete
    n=len(rounds[FAMILIES[0]])
    if n<8 or n%4: return incomplete
    aa={}; comparisons=[]; recovery=[]; execution=[]; exact={a:True for a in ARMS}
    host_ok=True; pressure_exposure=True
    for family,group in rounds.items():
        for i,r in enumerate(group):
            if r.get('order')!=order_for_round(i) or set(r.get('arms',{}))!=set(ARMS): return incomplete
            for arm,row in r['arms'].items():
                exact[arm] &= exact_trial(row,refs[family]); host_ok &= host_valid(row)
                if family=='pressure' and arm in (DIRECT_A,DIRECT_B):
                    pressure_exposure &= row.get('stats',{}).get('f8_direct_graph_calls',0)>0
        for key in metric_keys(family):
            vals=[tuple((r['arms'][a].get('metrics') or {}).get(key) for a in ARMS) for r in group]
            if not all(all(valid_number(x) for x in row) for row in vals): return incomplete
            ds=[a-b for _,_,a,b in vals]; mid=median((a+b)/2 for _,_,a,b in vals)
            p90=quantile(list(map(abs,ds)),.9); limit=max(5.,.015*mid); spread=max(10.,.05*mid)
            stable=abs(median(ds))<=limit and median(map(abs,ds))<=limit and p90<=spread
            band=max(5.,p90)
            aa[f'{family}:{key}']=dict(stable=stable,band_ms=band,baseline_ms=mid,
                median_signed_bias_ms=median(ds),median_absolute_difference_ms=median(map(abs,ds)),
                p90_absolute_difference_ms=p90,bias_limit_ms=limit,spread_limit_ms=spread,paired_differences_ms=ds)
            for candidate,inds,ref,j in ((SELECTIVE,(1,),FROZEN,0),(DIRECT,(2,3),FROZEN,0),(DIRECT,(2,3),SELECTIVE,1)):
                base=median(v[j] for v in vals)
                new=[sum(v[k] for k in inds)/len(inds) for v in vals]
                gains=[v[j]-x for v,x in zip(vals,new)]
                gain=median(gains); wins=sum(v[j]>max(v[k] for k in inds) for v in vals)
                worst=max(max(v[k] for k in inds) for v in vals)-max(v[j] for v in vals)
                comparisons.append(dict(workload=family,metric=key,candidate=candidate,reference=ref,
                    baseline_ms=base,candidate_ms=median(new),paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),
                    paired_gains_ms=gains,wins=wins,band_ms=band,worst_trial_delta_ms=worst,
                    nonregression=gain>=-band and (key!='p95_worst_gap_ms' or worst<=band),
                    beats_10_percent=gain>=max(band,TARGET_GAIN*base) and wins>=.75*n,
                    clear_incremental_win=gain>=max(MIN_GAIN_MS,band) and wins>=.75*n))
        for key in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
            diffs=[max(r['arms'][v]['stats'].get(key,0) for v in (DIRECT_A,DIRECT_B))-
                   r['arms'][SELECTIVE]['stats'].get(key,0) for r in group]
            recovery.append(dict(workload=family,metric=key,paired_deltas=diffs,passed=max(diffs)<=0))
        for key in ('steps','decode_calls','prefill_calls','total_target_forwards','prefill_graph_calls',
                    'f8_direct_graph_calls','prefix_copy_operations','f7_prefill_cuda_event_ms',
                    'f7_q1_cuda_event_ms','eager_verify_wall_ms'):
            execution.append(dict(workload=family,metric=key,
                medians={a:median(r['arms'][a]['stats'].get(key,0) for r in group) for a in ARMS}))
    direct=[c for c in comparisons if c['candidate']==DIRECT]
    targets=[c for c in direct if c['reference']==FROZEN and
             (c['workload'],c['metric']) in (('burst','p95_ttft_ms'),('pressure','p95_worst_gap_ms'))]
    increment=[c for c in direct if c['reference']==SELECTIVE and c['workload']=='pressure'
               and c['metric']=='p95_worst_gap_ms']
    target_ok=len(targets)==2 and all(c['beats_10_percent'] for c in targets)
    incremental_ok=len(increment)==1 and increment[0]['clear_incremental_win']
    nonreg=all(c['nonregression'] for c in direct)
    aa_ok=all(a['stable'] for a in aa.values())
    recovery_ok=all(r['passed'] for r in recovery)
    memory_ok=bool(memory.get('complete') and memory.get('passed'))
    eligible=bool(qualification and selection['mode']=='qualified' and all(exact.values()) and host_ok and
                  pressure_exposure and target_ok and incremental_ok and nonreg and aa_ok and recovery_ok and memory_ok)
    return dict(complete=True,decision='review-f8-direct-slot' if eligible else
                'benchmark-complete-exploratory-only' if selection['mode']=='exploratory-only' else
                'benchmark-complete-target-or-gate-not-met',qualified=eligible,auto_promoted=False,
                timed_exact=exact,host_controls_ok=host_ok,pressure_direct_exposure=bool(pressure_exposure),
                selection_mode=selection['mode'],aa_passed=aa_ok,aa=aa,target_10_percent_both=target_ok,
                incremental_pressure_win=incremental_ok,nonregression=nonreg,recovery_ok=recovery_ok,
                memory_ok=memory_ok,comparisons=comparisons,recovery=recovery,execution=execution,memory=memory)
