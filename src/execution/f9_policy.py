"""F.9 CPU-only bounded decode/verification selection and promotion policy."""
from collections import Counter
from statistics import median
from src.execution.f5r_policy import FAMILIES, exact_trial, metric_keys, quantile, valid_number
from src.execution.f5s_policy import FROZEN, case_labels
from src.execution.f7_policy import SELECTIVE

AUDIT='phase-f9-audit'
DECODE='phase-f9-decode-bucketed'
VERIFY='phase-f9-verify-graph'
COMBINED='phase-f9-combined'
VARIANTS=(DECODE,VERIFY,COMBINED)
A='phase-f9-candidate-a'
B='phase-f9-candidate-b'
ARMS=(FROZEN,SELECTIVE,A,B)
BUCKETS=(128,256,512,840)
MAX_VERIFY_GRAPHS=20
MIN_GAIN={'q1':1.,'verify':3.}
MEMORY_CAP=32.

def q1_key(lengths):
    if not lengths or min(lengths)<0 or max(lengths)>=839:
        raise ValueError('Invalid active Q1 positions')
    return next(s for s in BUCKETS if max(lengths)+1<=s)

def verify_key(slots,lengths,q):
    b=len(slots)
    if (not 1<=b<=8 or len(lengths)!=b or len(set(slots))!=b or
        any(not 0<=s<8 for s in slots) or min(lengths)<=0 or
        not 2<=q<=5 or max(lengths)+q>840):
        raise ValueError('Invalid eager verification state')
    # Q>1 uses indexed writes/gather for all B>1, including contiguous slots.
    # B=1 uses a direct physical slot slice, with exact old=extent-q.
    return (b,q,max(lengths)+q, f'slot-{slots[0]}' if b==1 else 'gather')

def capture_plan(audits,limit=MAX_VERIFY_GRAPHS):
    if set(audits)!=set(FAMILIES) or not 1<=limit<=MAX_VERIFY_GRAPHS:
        raise ValueError('Incomplete replay audit')
    qcounts=Counter(); vcounts=Counter(); per={}
    for f,row in audits.items():
        q=Counter(e['key'] for e in row['stats']['f9_q1_events'] if e['key']<840)
        v=Counter(tuple(e['key']) for e in row['stats']['f9_verify_events'])
        qcounts.update(q); vcounts.update(v); per[f]=(q,v)
    # Greedy coverage across all three workloads; repeated exact keys first,
    # then round-robin unique keys so Pressure cannot starve Burst/Cold.
    chosen=[]
    for k,n in vcounts.most_common():
        if n>1 and len(chosen)<limit: chosen.append(k)
    pending={f:[k for k,_ in per[f][1].most_common() if k not in chosen] for f in FAMILIES}
    while len(chosen)<limit and any(pending.values()):
        for f in ('pressure','burst','cold-no-prefix'):
            while pending[f] and pending[f][0] in chosen: pending[f].pop(0)
            if pending[f] and len(chosen)<limit: chosen.append(pending[f].pop(0))
    return dict(q1_keys=sorted(qcounts),verify_keys=[list(k) for k in chosen],
        counts={**{name('q1',k):v for k,v in qcounts.items()},**{name('verify',k):vcounts[k] for k in chosen}},
        coverage={f:dict(q1_calls=sum(q.values()),verify_calls=sum(v.values()),
            verify_captured_calls=sum(v[k] for k in chosen)) for f,(q,v) in per.items()})

def name(kind,key):
    return f'q1:{key}' if kind=='q1' else 'verify:'+':'.join(map(str,key))

def probe_order(i):
    return ('reference','candidate') if i%2==0 else ('candidate','reference')

def select_shapes(plan,probes):
    expected={name('q1',k) for k in plan['q1_keys']}|{name('verify',k) for k in plan['verify_keys']}
    if set(probes)!=expected: raise ValueError(f'Incomplete graph probe: {expected-set(probes)}')
    rows=[]; keys={'q1':[],'verify':[]}
    for label,record in probes.items():
        kind,key=record['kind'],record['key']; states=record['states']
        if label!=name(kind,key) or not states: raise ValueError('Incomplete state probe')
        pairs=[p for s in states for p in s['pairs']]
        if any(len(s['pairs'])<4 or len(s['pairs'])%2 or
               any(p['order']!=list(probe_order(i)) for i,p in enumerate(s['pairs'])) for s in states):
            raise ValueError('Require at least four balanced matched pairs per state')
        for p in pairs:
            if not all(valid_number(p[a][m]) for a in ('reference','candidate') for m in ('wall_ms','event_ms')):
                raise ValueError('Invalid timing')
        exact=all(s['exact_tokens'] and s['exact_kv'] and s['exact_margins'] and s['logical_lengths']
                  and s['output_owned'] for s in states)
        ds=[p['reference']['wall_ms']-p['candidate']['wall_ms'] for p in pairs]
        es=[p['reference']['event_ms']-p['candidate']['event_ms'] for p in pairs]
        # Robust lower-half statistic prevents one bimodal eager outlier
        # determining selection (F.8's C256 issue).
        gain=median(ds); lower=quantile(ds,.25); wins=sum(d>0 for d in ds)
        passed=exact and gain>=MIN_GAIN[kind] and lower>0 and median(es)>0 and wins*4>=3*len(ds)
        row=dict(kind=kind,key=key,exact=exact,qualified=passed,median_gain_ms=gain,
                 p25_gain_ms=lower,median_event_gain_ms=median(es),wins=wins,pairs=len(ds),states=len(states),
                 observed_calls=plan['counts'][label],selected=passed)
        rows.append(row)
        if passed: keys[kind].append(key)
    mode='qualified' if any(keys.values()) else 'no-exact-shapes'
    if not any(keys.values()):
        exact=[r for r in rows if r['exact']]
        if exact:
            best=max(exact,key=lambda r:r['median_gain_ms'])
            keys[best['kind']]=[best['key']]; best['selected']=True; mode='exploratory-only'
    return dict(q1_keys=sorted(keys['q1']),verify_keys=sorted(keys['verify']),decisions=rows,mode=mode)

def variants_for(selection):
    d,v=bool(selection['q1_keys']),bool(selection['verify_keys'])
    return [x for x,ok in zip(VARIANTS,(d,v,d and v)) if ok]

def numerical_gate(rows,refs,ties,variant,selection):
    failures=[k for k in case_labels() if not exact_trial(rows.get(k,{}),refs.get(k))
              or not (rows.get(k,{}).get('audit') or {}).get('complete')
              or not rows.get(k,{}).get('f9_checks') or not all(rows[k]['f9_checks'].values())]
    q=Counter(); v=Counter()
    for r in rows.values():
        q.update(e['key'] for e in r.get('stats',{}).get('f9_q1_events',[]) if e['graph'])
        v.update(tuple(e['key']) for e in r.get('stats',{}).get('f9_verify_events',[]) if e['graph'])
    expected_q=set(selection['q1_keys']) if variant in (DECODE,COMBINED) else set()
    expected_v=set(map(tuple,selection['verify_keys'])) if variant in (VERIFY,COMBINED) else set()
    exposure=set(q)==expected_q and set(v)==expected_v
    actual_path_exposure=(not expected_q or bool(q)) and (not expected_v or bool(v)) and set(q)<=expected_q and set(v)<=expected_v
    tie_ok=len(ties)==20 and all(t['exact'] for t in ties)
    full=set(rows)==set(refs)==set(case_labels())
    tie_exp=all(any(t.get(f'f9_{k}_exposed') for t in ties) for k,enabled in
                [('q1',variant in (DECODE,COMBINED)),('verify',variant in (VERIFY,COMBINED))] if enabled)
    return dict(passed=bool(full and not failures and actual_path_exposure and tie_ok),full_matrix=full,
        failed_workloads=failures,passed_workloads=len(rows)-sum(k in rows for k in failures),
        selected_shapes_exercised=exposure,actual_path_exposure=actual_path_exposure,tie_targets_exact=tie_ok,
        tie_targets_exposed=sum(t['f9_exposed'] for t in ties),tie_exposure_ok=tie_exp,q1_graph_calls=sum(q.values()),
        verify_graph_calls=sum(v.values()))

def choose_candidate(gates,selection):
    # Combined only after both independent arms pass; no inexact component.
    good=[v for v in VARIANTS if gates.get(v,{}).get('passed')]
    if all(v in good for v in VARIANTS): return COMBINED
    eligible=[v for v in (VERIFY,DECODE) if v in good]
    if not eligible: return None
    def score(v):
        return sum(r['median_gain_ms']*r['observed_calls'] for r in selection['decisions']
                   if r['selected'] and r['kind']==('verify' if v==VERIFY else 'q1'))
    return max(eligible,key=score)

def order_for_round(i):
    return [ARMS[j] for j in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[i%4]]

def memory_summary(rows,refs,candidate):
    comparisons=[]
    for f in FAMILIES:
        group=rows.get(f,{})
        if not all(exact_trial(group.get(v,{}),refs[f]) for v in (FROZEN,SELECTIVE,candidate)): continue
        peaks={v:dict(allocated_mib=group[v]['metrics']['peak_allocated_mib'],
                    reserved_mib=group[v]['gpu_telemetry']['peak_reserved_mib']) for v in (FROZEN,SELECTIVE,candidate)}
        for ref in (FROZEN,SELECTIVE):
            a=peaks[candidate]['allocated_mib']-peaks[ref]['allocated_mib']
            b=peaks[candidate]['reserved_mib']-peaks[ref]['reserved_mib']
            comparisons.append(dict(workload=f,reference=ref,peaks=peaks,allocated_delta_mib=a,
                                    reserved_delta_mib=b,passed=max(a,b)<=MEMORY_CAP))
    return dict(complete=len(comparisons)==6,passed=len(comparisons)==6 and all(c['passed'] for c in comparisons),
                comparisons=comparisons)

def benchmark_summary(rounds,refs,memory,candidate,selection,*,tie_exposure_ok,all_selected_shapes_exercised):
    from phase_f5s_benchmark import host_valid
    incomplete=dict(complete=False,qualified=False,decision='incomplete-benchmark',auto_promoted=False)
    if set(rounds)!=set(FAMILIES) or len({len(x) for x in rounds.values()})!=1: return incomplete
    n=len(rounds[FAMILIES[0]])
    if n<8 or n%4: return incomplete
    aa={}; comparisons=[]; recover=[]; execution=[]; exact=dict.fromkeys(ARMS,True); host=True
    exposure={'q1':False,'verify':False}
    for f,group in rounds.items():
        for i,r in enumerate(group):
            if r['order']!=order_for_round(i) or set(r['arms'])!=set(ARMS): return incomplete
            for arm,row in r['arms'].items():
                exact[arm]&=exact_trial(row,refs[f]); host&=host_valid(row)
                if arm in (A,B):
                    for k in exposure: exposure[k]|=row['stats'].get(f'f9_{k}_graph_calls',0)>0
        for key in metric_keys(f):
            vals=[tuple((r['arms'][a].get('metrics') or {}).get(key) for a in ARMS) for r in group]
            if not all(all(valid_number(x) for x in v) for v in vals): return incomplete
            ds=[a-b for _,_,a,b in vals]; mid=median((a+b)/2 for _,_,a,b in vals)
            p90=quantile(list(map(abs,ds)),.9); limit=max(5.,.015*mid); spread=max(10.,.05*mid)
            band=max(5.,p90)
            aa[f'{f}:{key}']=dict(stable=abs(median(ds))<=limit and median(map(abs,ds))<=limit and p90<=spread,
                band_ms=band,median_signed_bias_ms=median(ds),median_absolute_difference_ms=median(map(abs,ds)),
                p90_absolute_difference_ms=p90,bias_limit_ms=limit,spread_limit_ms=spread,paired_differences_ms=ds)
            for cand,inds,ref,j in ((SELECTIVE,(1,),FROZEN,0),(candidate,(2,3),FROZEN,0),(candidate,(2,3),SELECTIVE,1)):
                base=median(v[j] for v in vals); new=[sum(v[k] for k in inds)/len(inds) for v in vals]
                gains=[v[j]-x for v,x in zip(vals,new)]; gain=median(gains)
                wins=sum(v[j]>max(v[k] for k in inds) for v in vals)
                worst=max(max(v[k] for k in inds) for v in vals)-max(v[j] for v in vals)
                comparisons.append(dict(workload=f,metric=key,candidate=cand,reference=ref,baseline_ms=base,
                    candidate_ms=median(new),paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),
                    paired_gains_ms=gains,wins=wins,band_ms=band,worst_trial_delta_ms=worst,
                    nonregression=gain>=-band and (key!='p95_worst_gap_ms' or worst<=band),
                    beats_10_percent=gain>=max(band,.1*base) and wins>=.75*n,
                    clear_incremental_win=gain>=max(3.,band) and wins>=.75*n))
        for k in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
            ds=[max(r['arms'][a]['stats'].get(k,0) for a in (A,B))-r['arms'][SELECTIVE]['stats'].get(k,0) for r in group]
            recover.append(dict(workload=f,metric=k,paired_deltas=ds,passed=max(ds)<=0))
        for k in ('steps','decode_calls','prefill_calls','graph_decode_calls','verify_calls',
                  'f9_q1_graph_calls','f9_verify_graph_calls','f9_actual_eager_verify_wall_ms',
                  'f9_verify_graph_wall_ms','f7_q1_cuda_event_ms','f7_prefill_cuda_event_ms','total_target_forwards'):
            execution.append(dict(workload=f,metric=k,medians={a:median(r['arms'][a]['stats'].get(k,
                r['arms'][a]['stats'].get('eager_verify_wall_ms',0) if k=='f9_actual_eager_verify_wall_ms' else 0) for r in group) for a in ARMS}))
    direct=[c for c in comparisons if c['candidate']==candidate]
    targets=[c for c in direct if c['reference']==FROZEN and (c['workload'],c['metric']) in
             (('burst','p95_ttft_ms'),('pressure','p95_worst_gap_ms'))]
    inc=[c for c in direct if c['reference']==SELECTIVE and c['workload']=='pressure' and c['metric']=='p95_worst_gap_ms']
    target_ok=len(targets)==2 and all(c['beats_10_percent'] for c in targets)
    increment=len(inc)==1 and inc[0]['clear_incremental_win']
    nonreg=all(c['nonregression'] for c in direct); aa_ok=all(x['stable'] for x in aa.values())
    rec=all(x['passed'] for x in recover); mem=memory['complete'] and memory['passed']
    exp=all(exposure[k] for k,enabled in [('q1',candidate in (DECODE,COMBINED)),('verify',candidate in (VERIFY,COMBINED))] if enabled)
    eligible=bool(selection['mode']=='qualified' and tie_exposure_ok and all_selected_shapes_exercised and all(exact.values()) and host and exp and target_ok
                  and increment and nonreg and aa_ok and rec and mem)
    return dict(complete=True,qualified=eligible,decision='review-f9-candidate' if eligible else
                'benchmark-complete-exploratory-only' if selection['mode']=='exploratory-only' else
                'benchmark-complete-target-or-gate-not-met',auto_promoted=False,candidate=candidate,
                timed_exact=exact,host_controls_ok=host,graph_exposure=exposure,tie_exposure_ok=tie_exposure_ok,
                all_selected_shapes_exercised=all_selected_shapes_exercised,aa_passed=aa_ok,aa=aa,
                target_10_percent_both=target_ok,incremental_pressure_win=increment,nonregression=nonreg,
                recovery_ok=rec,memory_ok=mem,comparisons=comparisons,execution=execution,recovery=recover,memory=memory)
