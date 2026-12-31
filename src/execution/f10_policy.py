"""F.10 bounded routing, matched-state selection and end-to-end gates (CPU only)."""
from collections import Counter
from statistics import median
from src.execution.f5r_policy import FAMILIES, exact_trial, metric_keys, quantile, valid_number
from src.execution.f5s_policy import FROZEN, case_labels
from src.execution.f9_policy import COMBINED as F9, verify_key, probe_order, MEMORY_CAP

AUDIT='phase-f10-audit'
COVERAGE='phase-f10-coverage'
GROUPED='phase-f10-grouped'
A='phase-f10-candidate-a'
B='phase-f10-candidate-b'
ARMS=(FROZEN,F9,A,B)
EXTENTS=(128,256,512,544,576,800,840)
EXTRA_EXTENTS=(544,576,800)
MAX_GROUPS=4
MAX_EXTRA_VERIFY=10

def extent_key(lengths,available):
    if not lengths or min(lengths)<0 or max(lengths)>=839:
        raise ValueError('Invalid ordinary decode positions')
    # Preserve F.9's original bucket ranges; do not silently use a qualified
    # longer graph for an unqualified smaller-context family.
    m=max(lengths); available=set(available)
    if m<128: eligible=(128,)
    elif m<256: eligible=(256,)
    elif m<512: eligible=(512,)
    elif m<576: eligible=(544,576)
    elif m<800: eligible=(800,)
    else: eligible=()
    return next((k for k in eligible if k in available and m<k),840)

def group_key(lengths):
    """Only short/long mixed batches, independent of request and workload IDs."""
    if not lengths or len(lengths)>8 or min(lengths)<0 or max(lengths)>=839:
        raise ValueError('Invalid group positions')
    short=sum(x<256 for x in lengths)
    long=sum(576<=x<800 for x in lengths)
    return (short,long) if short and long and short+long==len(lengths) else None

def route(lengths,q1,groups):
    g=group_key(lengths)
    if g in groups: return ('group',g)
    k=extent_key(lengths,q1)
    return ('full',840) if k==840 else ('q1',k)

def label(kind,key):
    return kind+':'+(':'.join(map(str,key)) if isinstance(key,(tuple,list)) else str(key))

def risk_rows(events,trace,*,graph_only=False):
    """Actual guarded committed decisions, not padding or unused draft logits."""
    out=[]
    for e in events:
        if graph_only and not e['graph']: continue
        for rid,offset in zip(e['request_ids'],e['offsets'],strict=True):
            for d in trace.get(rid,[]):
                if d['source']!='padded-verify' or d['offset']!=offset: continue
                margins=d['margins'][:len(d['fast'])]
                tight=[m for m in margins if isinstance(m,(float,int)) and 0<=m<=.125]
                if tight and d.get('q1_recheck') is not None:
                    out.append(dict(request_id=rid,offset=offset,key=list(e['key']),graph=e['graph'],
                        min_margin=min(tight),q1_recheck=d['q1_recheck'],serial_checked=d['serial_checked'],
                        committed=d['committed']))
    return out

def make_plan(audits,base,stress):
    if set(audits)!=set(FAMILIES): raise ValueError('Incomplete F9 audit')
    base_q=set(base['q1_keys']); base_v=set(map(tuple,base['verify_keys']))
    q=Counter(); v=Counter(); g=Counter()
    for row in audits.values():
        for e in row['stats']['f9_q1_events']:
            lengths=e['old_lengths']
            old=extent_key(lengths,base_q)
            if old==840:
                for k in EXTRA_EXTENTS:
                    # 544 and 576 compete on identical medium states; 800 only long.
                    if (k in (544,576) and 512<=max(lengths)<k) or (k==800 and 576<=max(lengths)<800):
                        q[k]+=1
                key=group_key(lengths)
                if key is not None: g[key]+=1
        for e in row['stats']['f9_verify_events']:
            key=tuple(e['key'])
            if key not in base_v and key[2]<=256: v[key]+=1
    # Stress-only keys must have seen an actual near-boundary Stage A decision.
    stress_counts=Counter(tuple(r['key']) for rows in stress.values() for r in rows if tuple(r['key']) not in base_v)
    stress_keys=[k for k,_ in stress_counts.most_common(3)]
    keys=list(dict.fromkeys([*stress_keys,*[k for k,_ in v.most_common()]]))[:MAX_EXTRA_VERIFY]
    return dict(q1_keys=sorted(q),verify_keys=[list(k) for k in keys],
        group_keys=[list(k) for k,_ in g.most_common(MAX_GROUPS)],
        stress_keys=[list(k) for k in stress_keys if k in keys],
        counts={**{label('q1',k):n for k,n in q.items()},
                **{label('verify',k):v[k]+stress_counts[k] for k in keys},
                **{label('group',k):g[k] for k,_ in g.most_common(MAX_GROUPS)}})

def decide(kind,key,record,count):
    states=record['states']
    if not states: raise ValueError('Missing matched state '+label(kind,key))
    pairs=[p for s in states for p in s['pairs']]
    if any(len(s['pairs'])<4 or len(s['pairs'])%2 or any(p['order']!=list(probe_order(i))
               for i,p in enumerate(s['pairs'])) for s in states):
        raise ValueError('Unbalanced matched pairs')
    if not all(valid_number(p[a][m]) for p in pairs for a in ('reference','candidate') for m in ('wall_ms','event_ms')):
        raise ValueError('Invalid timing')
    exact=all(all(s[k] for k in ('exact_tokens','exact_kv','exact_margins','logical_lengths','output_owned')) for s in states)
    d=[p['reference']['wall_ms']-p['candidate']['wall_ms'] for p in pairs]
    e=[p['reference']['event_ms']-p['candidate']['event_ms'] for p in pairs]
    threshold=3. if kind=='verify' else 1.
    passed=exact and median(d)>=threshold and quantile(d,.25)>0 and median(e)>0 and sum(x>0 for x in d)*4>=3*len(d)
    return dict(kind=kind,key=key,exact=exact,qualified=passed,selected=passed,median_gain_ms=median(d),
        p25_gain_ms=quantile(d,.25),median_event_gain_ms=median(e),wins=sum(x>0 for x in d),
        pairs=len(d),states=len(states),observed_calls=count)

def select_coverage(plan,records,base):
    expected={label(k,v) for k,keys in (('q1',plan['q1_keys']),('verify',plan['verify_keys'])) for v in keys}
    if set(records)!=expected: raise ValueError(f'Incomplete coverage probe: {expected-set(records)}')
    rows=[decide(r['kind'],r['key'],r,plan['counts'][n]) for n,r in records.items()]
    # One medium extent: compare both using matched states; avoid extra residency.
    medium=[r for r in rows if r['kind']=='q1' and r['key'] in (544,576) and r['qualified']]
    if medium:
        winner=max(medium,key=lambda r:r['median_gain_ms']*r['observed_calls'])
        for r in medium: r['selected']=r is winner
    q=sorted(set(base['q1_keys'])|{r['key'] for r in rows if r['kind']=='q1' and r['selected']})
    v=sorted(set(map(tuple,base['verify_keys']))|{tuple(r['key']) for r in rows if r['kind']=='verify' and r['selected']})
    return dict(q1_keys=q,verify_keys=[list(k) for k in v],group_keys=[],decisions=rows,
        new_shape_count=sum(r['selected'] for r in rows))

def select_grouped(plan,records,coverage):
    expected={label('group',k) for k in plan['group_keys']}
    if set(records)!=expected: raise ValueError(f'Incomplete grouped probe: {expected-set(records)}')
    rows=[decide('group',r['key'],r,plan['counts'][n]) for n,r in records.items()]
    return {**coverage,'group_keys':[r['key'] for r in rows if r['selected']],
            'decisions':[*coverage['decisions'],*rows],
            'new_shape_count':coverage['new_shape_count']+sum(r['selected'] for r in rows)}

def order_for_round(i):
    return [ARMS[j] for j in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[i%4]]

def numerical_gate(rows,refs,ties,selection,stress_labels,baseline=None,stress_mining=None,stress_qualification=None):
    full=set(rows)==set(refs)==set(case_labels())
    failed=[f for f in refs if not exact_trial(rows.get(f,{}),refs[f]) or
        not (rows.get(f,{}).get('audit') or {}).get('complete') or
        not rows.get(f,{}).get('f10_checks') or not all(rows[f]['f10_checks'].values())]
    q=set(); v=set(); groups=set(); risks=[]; coverage={}
    for f,r in rows.items():
        s=r.get('stats',{}); events=s.get('f9_q1_events',[])
        for e in events:
            kind,key=e['route']
            if kind=='q1': q.add(key)
            elif kind=='group': groups.add(tuple(key))
        v.update(tuple(e['key']) for e in s.get('f9_verify_events',[]) if e['graph'])
        risks.extend(dict(workload=f,**x) for x in risk_rows(s.get('f9_verify_events',[]),
                     s.get('f10_decision_trace',{}),graph_only=True))
        if f in FAMILIES:
            coverage[f]=dict(calls=len(events),optimized=sum(e['graph'] for e in events),
                grouped=sum(e['route'][0]=='group' for e in events))
    # A grouped path can legitimately supersede its uniform bucket everywhere.
    required_q=set(selection['q1_keys'])
    expected_g=set(map(tuple,selection['group_keys'])); expected_v=set(map(tuple,selection['verify_keys']))
    if expected_g: required_q.discard(800)
    exposed=required_q<=q<=set(selection['q1_keys']) and v==expected_v and groups==expected_g
    tie_ok=len(ties)==20 and all(t['exact'] for t in ties)
    stress=[x for x in risks if x['workload'] in stress_labels]
    # Explicitly distinguish the F.5S independent held-out tripwire from
    # previously mined training/stress seeds. Never count an unrelated tie.
    held=[x for x in stress if x['workload'].endswith(('10007','271828','104729'))]
    matched=[]
    for x in stress:
        for r in (stress_mining or {}).get(x['workload'],{}).get('risks',[]):
            if all(x[k]==r[k] for k in ('request_id','offset','key','min_margin','q1_recheck','serial_checked','committed')):
                matched.append(x);break
    test_only=stress_qualification or {}
    test_only_matches=[]
    for f,r in test_only.items():
        if not r.get('exact'):continue
        for x in r.get('graph_risks',[]):
            if any(all(x[k]==y[k] for k in ('request_id','offset','key','min_margin','q1_recheck','serial_checked','committed'))
                   for y in (stress_mining or {}).get(f,{}).get('risks',[])):
                test_only_matches.append(dict(workload=f,**x))
    extra_stress_ok=(set(test_only)==set(stress_labels) and all(r.get('exact') for r in test_only.values())
                     and any(x['workload'].endswith(('10007','271828','104729')) for x in test_only_matches))
    recovery=[]
    if baseline is not None:
        for f,r in rows.items():
            for key in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
                delta=r.get('stats',{}).get(key,0)-baseline[f]['stats'].get(key,0)
                if delta>0:recovery.append(dict(workload=f,metric=key,delta=delta))
    return dict(passed=bool(full and not failed and tie_ok and q and (not expected_g or groups) and (not expected_v or v)),
        full_matrix=full,failed_workloads=failed,passed_workloads=len(rows)-len(failed),
        tie_targets_exact=tie_ok,q1_tie_exposure=any(t.get('f9_q1_exposed') for t in ties),
        all_selected_shapes_exercised=exposed,actual_q1_keys=sorted(q),actual_verify_keys=sorted(v),
        actual_group_keys=sorted(groups),guarded_graph_rows=risks,stress_guarded_graph_rows=stress,heldout_guarded_graph_rows=held,
        matched_stress_guard_rows=matched,verify_tie_exposure_ok=any(x in matched for x in held),
        stress_qualification_ok=extra_stress_ok,test_only_matched_guard_rows=test_only_matches,
        numerical_recovery_ok=not recovery,numerical_recovery_regressions=recovery,coverage=coverage)

def choose_candidate(gates,selections):
    # Strict correctness first; exposure/timing gate remains explicit in final report.
    eligible=[v for v in (GROUPED,COVERAGE) if gates.get(v,{}).get('passed') and selections[v]['new_shape_count']
              and (v!=GROUPED or selections[v]['group_keys'])]
    strictly_exposed=[v for v in eligible if all(gates[v].get(k) for k in
        ('all_selected_shapes_exercised','q1_tie_exposure','verify_tie_exposure_ok','numerical_recovery_ok','stress_qualification_ok'))]
    return next(iter(strictly_exposed or eligible),None)

def memory_summary(rows,refs,candidate):
    checks=[]
    for f in FAMILIES:
        r=rows[f]
        if not all(exact_trial(r.get(v,{}),refs[f]) for v in (FROZEN,F9,candidate)): continue
        for ref in (FROZEN,F9):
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
            for cand,inds,ref,j in ((F9,(1,),FROZEN,0),(candidate,(2,3),FROZEN,0),(candidate,(2,3),F9,1)):
                base=median(v[j] for v in vals); new=[sum(v[t] for t in inds)/len(inds) for v in vals]
                gains=[v[j]-x for v,x in zip(vals,new)]; gain=median(gains)
                wins=sum(v[j]>max(v[t] for t in inds) for v in vals)
                worst=max(max(v[t] for t in inds) for v in vals)-max(v[j] for v in vals)
                comparisons.append(dict(workload=f,metric=k,candidate=cand,reference=ref,baseline_ms=base,
                    candidate_ms=median(new),paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),wins=wins,
                    paired_gains_ms=gains,band_ms=band,nonregression=gain>=-band and (k!='p95_worst_gap_ms' or worst<=band),
                    clear_incremental_win=gain>=max(3.,band) and wins>=.75*n))
        for k in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
            ds=[max(r['arms'][a]['stats'].get(k,0) for a in (A,B))-r['arms'][F9]['stats'].get(k,0) for r in group]
            recovery.append(dict(workload=f,metric=k,paired_deltas=ds,passed=max(ds)<=0))
        for k in ('graph_decode_calls','f9_q1_graph_calls','f10_group_calls','f9_verify_graph_calls','f7_q1_cuda_event_ms',
                  'f7_prefill_cuda_event_ms','f9_verify_graph_wall_ms','f9_actual_eager_verify_wall_ms','total_target_forwards'):
            execution.append(dict(workload=f,metric=k,medians={a:median(r['arms'][a]['stats'].get(k,0) for r in group) for a in ARMS}))
    direct=[c for c in comparisons if c['candidate']==candidate]
    target_spec={('burst','p95_ttft_ms'):10,('burst','makespan_ms'):15,
                 ('pressure','makespan_ms'):10,('pressure','p95_worst_gap_ms'):10}
    targets=[dict(workload=c['workload'],metric=c['metric'],target_percent=target_spec[(c['workload'],c['metric'])],
             passed=c['gain_percent']>=target_spec[(c['workload'],c['metric'])] and c['clear_incremental_win'])
        for c in direct if c['reference']==FROZEN and (c['workload'],c['metric']) in target_spec]
    inc=[c for c in direct if c['reference']==F9 and c['metric']=='makespan_ms']
    coverage=[(sum(r['arms'][a]['stats'].get('f9_q1_graph_calls',0) for r in group for a in (A,B)),
               sum(r['arms'][a]['stats'].get('graph_decode_calls',0) for r in group for a in (A,B))) for group in rounds.values()]
    optimized=sum(a for a,b in coverage); calls=sum(b for a,b in coverage); fraction=optimized/max(1,calls)
    flags=dict(timed_exact=all(exact.values()),host_controls_ok=host,aa_passed=all(x['stable'] for x in aa.values()),
        target_passed=len(targets)==4 and all(t['passed'] for t in targets),
        incremental_makespan_win=any(c['clear_incremental_win'] for c in inc),
        nonregression=all(c['nonregression'] for c in direct),recovery_ok=all(x['passed'] for x in recovery),
        memory_ok=memory['complete'] and memory['passed'],decode_coverage_ok=fraction>=.85,
        numerical_ok=gate['passed'],numerical_recovery_ok=gate.get('numerical_recovery_ok',False),
        all_selected_shapes_exercised=gate['all_selected_shapes_exercised'],
        stress_qualification_ok=gate.get('stress_qualification_ok',False),
        tie_exposure_ok=gate['q1_tie_exposure'] and gate['verify_tie_exposure_ok'])
    eligible=all(flags.values())
    return dict(complete=True,qualified=eligible,auto_promoted=False,decision='review-f10-candidate' if eligible else
        'benchmark-complete-target-or-gate-not-met',candidate=candidate,**flags,aa=aa,exact_by_arm=exact,
        optimized_q1_calls=optimized,total_q1_calls=calls,optimized_q1_fraction=fraction,targets=targets,
        comparisons=comparisons,recovery=recovery,execution=execution,memory=memory)
