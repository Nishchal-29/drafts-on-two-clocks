"""F.11: trace-derived exact prefill and folded-Q1 selection (CPU only)."""
from collections import Counter
from statistics import median
from src.execution.f5r_policy import FAMILIES, valid_number, quantile, exact_trial
from src.execution.f9_policy import probe_order
from src.execution.f10_policy import route, group_key, label
from src.execution.f7_policy import eligible_shape as short_shape

BASE='phase-f10-grouped'
PREFILL='phase-f11-prefill'
FOLDED='phase-f11-folded'
COMBINED='phase-f11-combined'
A='phase-f11-candidate-a'
B='phase-f11-candidate-b'
CRITICAL=(528,240,True)

def eligible_shape(key,max_length=840):
    if short_shape(key,max_length): return True
    if not isinstance(key,(tuple,list)) or len(key)!=3:return False
    old,q,final=key
    return type(old) is int and type(q) is int and type(final) is bool and old>=0 and old+q<=max_length and q in (240,256)

def prefill_key(key):
    return 'prefill:'+':'.join(map(str,(key[0],key[1],int(key[2]))))

def ordinary_route(lengths,q1,groups):
    return route_label(lengths,route(lengths,q1,groups))

def route_label(lengths,chosen):
    kind,k=chosen
    if kind=='full':
        g=group_key(lengths)
        return label('full',g) if g else None
    return label(kind,k)

def choices_for(route_name):
    if route_name in ('q1:256','q1:544'):
        return ['uniform:'+route_name.split(':')[1]]
    if route_name and route_name.startswith(('group:','full:')):
        _,a,b=route_name.split(':')
        return ['uniform:800','group:'+a+':'+b]
    return []

def make_plan(rows,short,base):
    prefill=Counter(); q1=Counter()
    for f in FAMILIES:
        for e in rows[f]['audit']['prefills']:
            k=(e['old'],e['chunk'],e['final'])
            if k not in short and eligible_shape(k) and k[1]>=240:prefill[k]+=1
        for e in rows[f]['stats']['f9_q1_events']:
            k=ordinary_route(e['old_lengths'],base['q1_keys'],list(map(tuple,base['group_keys'])))
            if choices_for(k):q1[k]+=1
    return dict(prefills=[list(k) for k in sorted(prefill)],routes=sorted(q1),
                counts={**{prefill_key(k):n for k,n in prefill.items()},**q1},
                folded_graphs=sorted({v for k in q1 for v in choices_for(k)}))

def probe_name(route_name,choice):
    return route_name+'|'+choice

def decision(record,*,critical=False,minimum=4):
    states=record['states']; pairs=[p for s in states for p in s['pairs']]
    minimum=max(minimum,8 if critical else 4)
    if not states or any(len(s['pairs'])<minimum or len(s['pairs'])%2 or
       any(p['order']!=list(probe_order(i)) for i,p in enumerate(s['pairs'])) for s in states):
        raise ValueError('Incomplete/bad paired probe')
    if not all(valid_number(p[a][m]) for p in pairs for a in ('reference','candidate') for m in ('wall_ms','event_ms')):
        raise ValueError('Invalid probe timing')
    exact=all(all(s[k] for k in ('exact_tokens','exact_kv','exact_margins','logical_lengths','output_owned')) for s in states)
    d=[p['reference']['wall_ms']-p['candidate']['wall_ms'] for p in pairs]
    ev=[p['reference']['event_ms']-p['candidate']['event_ms'] for p in pairs]
    tail=quantile([p['reference']['wall_ms'] for p in pairs],.9)-quantile([p['candidate']['wall_ms'] for p in pairs],.9)
    # A priority tail shape can qualify on a real tail win without the F.8
    # arbitrary 3ms median cutoff. It must still be median-nonregressing.
    qualified=exact and ((median(d)>=1 and quantile(d,.25)>0 and median(ev)>0 and sum(x>0 for x in d)*4>=3*len(d)) or
        (critical and median(d)>=0 and quantile(d,.25)>=-.5 and tail>=2 and median(ev)>=-.25))
    return dict(exact=exact,qualified=qualified,median_gain_ms=median(d),p25_gain_ms=quantile(d,.25),
                median_event_gain_ms=median(ev),p90_wall_gain_ms=tail,pairs=len(pairs),states=len(states))

def select(plan,records,minimum=4):
    expected={prefill_key(k) for k in plan['prefills']}|{probe_name(k,c) for k in plan['routes'] for c in choices_for(k)}
    if set(records)!=expected:raise ValueError(f'Probe set mismatch: missing {expected-set(records)} extra {set(records)-expected}')
    dec={n:decision(r,critical=n==prefill_key(CRITICAL),minimum=minimum) for n,r in records.items()}
    prefills=[k for k in plan['prefills'] if dec[prefill_key(k)]['qualified']]
    folded={}
    for k in plan['routes']:
        candidates=[c for c in choices_for(k) if dec[probe_name(k,c)]['qualified']]
        if candidates:folded[k]=max(candidates,key=lambda c:dec[probe_name(k,c)]['median_gain_ms'])
    variants={}
    if prefills:variants[PREFILL]=dict(prefills=prefills,folded={})
    if folded:variants[FOLDED]=dict(prefills=[],folded=folded)
    if prefills and folded:variants[COMBINED]=dict(prefills=prefills,folded=folded)
    return dict(decisions=dec,variants=variants)

def choose_candidate(gates,selection,plan):
    eligible=[v for v,g in gates.items() if g['passed']]
    if not eligible:return None
    def gain(v):
        s=selection['variants'][v];d=selection['decisions'];counts=plan['counts']
        return sum(d[prefill_key(k)]['median_gain_ms']*counts[prefill_key(k)] for k in s['prefills'])+sum(
            d[probe_name(k,c)]['median_gain_ms']*counts[k] for k,c in s['folded'].items())
    return max(eligible,key=gain)

def numerical_gate(rows,refs,selection,inherited):
    prefill=set();folded=set();failed=[]
    for f,r in rows.items():
        s=r.get('stats',{})
        prefill.update(prefill_key((e['old'],e['chunk'],e['final'])) for e in s.get('prefill_graph_events',[]))
        folded.update(e['f11_route'] for e in s.get('f9_q1_events',[]) if e.get('f11_folded'))
        if not exact_trial(r,refs[f]) or not r.get('f11_checks') or not all(r['f11_checks'].values()):failed.append(f)
    required=('passed','tie_targets_exact','q1_tie_exposure','all_selected_shapes_exercised','verify_tie_exposure_ok','numerical_recovery_ok','stress_qualification_ok')
    exposure=set(map(prefill_key,selection['prefills']))<=prefill and folded==set(selection['folded'])
    return dict(passed=set(rows)==set(refs) and not failed and exposure and all(inherited.get(k) for k in required),
                failed_workloads=failed,selected_shapes_exercised=exposure,actual_prefills=sorted(prefill),actual_folded_routes=sorted(folded),
                inherited=inherited)

from src.execution.f5s_policy import FROZEN
from src.execution.f5r_policy import metric_keys
from src.execution.f9_policy import MEMORY_CAP
ARMS=(FROZEN,BASE,A,B)

def order_for_round(i):
    return [ARMS[j] for j in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[i%4]]

def memory_summary(rows,refs,candidate):
    checks=[]
    for f in FAMILIES:
        r=rows[f]
        if not all(exact_trial(r.get(v,{}),refs[f]) for v in (FROZEN,BASE,candidate)): continue
        for ref in (FROZEN,BASE):
            a=r[candidate]['metrics']['peak_allocated_mib']-r[ref]['metrics']['peak_allocated_mib']
            b=r[candidate]['gpu_telemetry']['peak_reserved_mib']-r[ref]['gpu_telemetry']['peak_reserved_mib']
            checks.append(dict(workload=f,reference=ref,allocated_delta_mib=a,reserved_delta_mib=b,passed=max(a,b)<=MEMORY_CAP))
    return dict(complete=len(checks)==6,passed=len(checks)==6 and all(c['passed'] for c in checks),comparisons=checks)

def benchmark_summary(rounds,refs,memory,candidate,gate):
    from phase_f5s_benchmark import host_valid
    incomplete=dict(complete=False,qualified=False,decision='incomplete-benchmark',auto_promoted=False)
    if set(rounds)!=set(FAMILIES) or len({len(x) for x in rounds.values()})!=1: return incomplete
    n=len(rounds[FAMILIES[0]])
    if n<8 or n%4: return incomplete
    aa={}; comparisons=[]; recovery=[]; execution=[]; exact=dict.fromkeys(ARMS,True); host=True
    for f,group in rounds.items():
        for i,r in enumerate(group):
            if r['order']!=order_for_round(i) or set(r['arms'])!=set(ARMS): return incomplete
            for arm,row in r['arms'].items():
                exact[arm]&=exact_trial(row,refs[f]); host &= host_valid(row)
        for k in metric_keys(f):
            vals=[tuple((r['arms'][a].get('metrics') or {}).get(k) for a in ARMS) for r in group]
            if not all(all(valid_number(x) for x in v) for v in vals): return incomplete
            ds=[a-b for _,_,a,b in vals]; mid=median((a+b)/2 for _,_,a,b in vals)
            p90=quantile(list(map(abs,ds)),.9); limit=max(5.,.015*mid); spread=max(10.,.05*mid); band=max(5.,p90)
            aa[f'{f}:{k}']=dict(stable=abs(median(ds))<=limit and median(map(abs,ds))<=limit and p90<=spread,
                band_ms=band,median_signed_bias_ms=median(ds),median_absolute_difference_ms=median(map(abs,ds)),
                p90_absolute_difference_ms=p90,bias_limit_ms=limit,spread_limit_ms=spread,paired_differences_ms=ds)
            for cand,inds,ref,j in ((BASE,(1,),FROZEN,0),(candidate,(2,3),FROZEN,0),(candidate,(2,3),BASE,1)):
                base=median(v[j] for v in vals); new=[sum(v[t] for t in inds)/len(inds) for v in vals]
                gains=[v[j]-x for v,x in zip(vals,new)]; gain=median(gains)
                wins=sum(v[j]>max(v[t] for t in inds) for v in vals)
                worst=max(max(v[t] for t in inds) for v in vals)-max(v[j] for v in vals)
                comparisons.append(dict(workload=f,metric=k,candidate=cand,reference=ref,baseline_ms=base,
                    candidate_ms=median(new),paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),wins=wins,
                    paired_gains_ms=gains,band_ms=band,nonregression=gain>=-band and (k!='p95_worst_gap_ms' or worst<=band),
                    clear_incremental_win=gain>=max(3.,band) and wins>=.75*n))
        for k in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
            ds=[max(r['arms'][a]['stats'].get(k,0) for a in (A,B))-r['arms'][BASE]['stats'].get(k,0) for r in group]
            recovery.append(dict(workload=f,metric=k,paired_deltas=ds,passed=max(ds)<=0))
        for k in ('graph_decode_calls','f9_q1_graph_calls','f10_group_calls','f11_folded_calls','prefill_graph_calls','f9_verify_graph_calls','f7_q1_cuda_event_ms',
                  'f7_prefill_cuda_event_ms','f9_verify_graph_wall_ms','f9_actual_eager_verify_wall_ms','total_target_forwards'):
            execution.append(dict(workload=f,metric=k,medians={a:median(r['arms'][a]['stats'].get(k,0) for r in group) for a in ARMS}))
    direct=[c for c in comparisons if c['candidate']==candidate]
    target_spec={('burst','p95_ttft_ms'):10,('burst','makespan_ms'):18,
                 ('pressure','makespan_ms'):15,('pressure','p95_worst_gap_ms'):10}
    targets=[dict(workload=c['workload'],metric=c['metric'],target_percent=target_spec[(c['workload'],c['metric'])],
             passed=c['gain_percent']>=target_spec[(c['workload'],c['metric'])] and c['clear_incremental_win'])
        for c in direct if c['reference']==FROZEN and (c['workload'],c['metric']) in target_spec]
    inc=[c for c in direct if c['reference']==BASE and c['metric']=='makespan_ms']
    coverage=[(sum(r['arms'][a]['stats'].get('f11_optimized_q1_calls',0) for r in group for a in (A,B)),
               sum(r['arms'][a]['stats'].get('graph_decode_calls',0) for r in group for a in (A,B))) for group in rounds.values()]
    optimized=sum(a for a,b in coverage); calls=sum(b for a,b in coverage); fraction=optimized/max(1,calls)
    flags=dict(timed_exact=all(exact.values()),host_controls_ok=host,aa_passed=all(x['stable'] for x in aa.values()),
        pressure_gap_goal=all(c['candidate_ms']<=85. for c in direct if c['reference']==FROZEN and c['workload']=='pressure' and c['metric']=='p95_worst_gap_ms'),
        cold_makespan_no_regression=all(c['paired_gain_ms']>=0 for c in direct if c['reference']==FROZEN and c['workload']=='cold-no-prefix' and c['metric']=='makespan_ms'),
        target_passed=len(targets)==4 and all(t['passed'] for t in targets),
        incremental_makespan_win=any(c['clear_incremental_win'] for c in inc),
        nonregression=all(c['nonregression'] for c in direct if not (c['reference']==FROZEN and c['workload']=='cold-no-prefix' and c['metric']=='p95_ttft_ms')),recovery_ok=all(x['passed'] for x in recovery),
        memory_ok=memory['complete'] and memory['passed'],decode_coverage_ok=fraction>=.98,
        numerical_ok=gate['passed'],numerical_recovery_ok=gate['inherited']['numerical_recovery_ok'],
        all_selected_shapes_exercised=gate['selected_shapes_exercised'],
        stress_qualification_ok=gate['inherited']['stress_qualification_ok'],
        tie_exposure_ok=gate['inherited']['q1_tie_exposure'] and gate['inherited']['verify_tie_exposure_ok'])
    eligible=all(flags.values())
    return dict(complete=True,qualified=eligible,auto_promoted=False,decision='review-f11-candidate' if eligible else
        'benchmark-complete-target-or-gate-not-met',candidate=candidate,**flags,aa=aa,exact_by_arm=exact,
        optimized_q1_calls=optimized,total_q1_calls=calls,optimized_q1_fraction=fraction,targets=targets,
        comparisons=comparisons,recovery=recovery,execution=execution,memory=memory,
        structural_cold_ttft_exception='Cold/no-prefix TTFT vs frozen is reported, but not a promotion gate because canonical chunking is mandatory; TTFT vs F.10 remains gated.')
