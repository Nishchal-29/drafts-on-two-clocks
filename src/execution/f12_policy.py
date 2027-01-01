"""F.12 deterministic closure policy, independent of CUDA."""
from collections import Counter
from statistics import median
from src.execution.f5r_policy import FAMILIES,exact_trial,valid_number,quantile,metric_keys
from src.execution.f5s_policy import FROZEN
from src.execution.f9_policy import MEMORY_CAP,name,probe_order
from src.execution.f11_policy import COMBINED as BASE,prefill_key,eligible_shape,CRITICAL
from src.execution.f10_policy import label

CANDIDATE='phase-f12-complete'
A='phase-f12-candidate-a'
B='phase-f12-candidate-b'
ARMS=(FROZEN,BASE,A,B)
MAX_ADDED_PREFILLS=5
MAX_ADDED_VERIFY=4
MAX_SHAPE_REGRESSION_MS=1.0
RECOVERY=('q1_recheck_calls','q1_recheck_rows','serial_target_calls')
EXACT_FIELDS=('exact_tokens','exact_kv','exact_margins','logical_lengths','output_owned')

def prefill_shape(event):
    return event['old'],event['chunk'],event['final']

def make_plan(n11,n9):
    """Admit only historically exact shapes observed as eager misses.
    The relaxed 1ms archive rule is for launch stability, not a speed claim.
    """
    if n11['candidate']!=BASE:raise ValueError('Require F.11 combined')
    selected=n11['selection']['variants'][BASE]
    # Preserve the original F.11 capture order, including shared pool allocation order.
    porder=[*map(tuple,n11['short_selection']['keys']),*map(tuple,selected['prefills'])]
    vorder=list(map(tuple,n11['base_selection']['verify_keys']))
    old_prefill=set(porder);old_verify=set(vorder)
    if len(porder)!=len(old_prefill) or len(vorder)!=len(old_verify):raise ValueError('Duplicate F.11 captures')
    counts={};missing_p=Counter();missing_v=Counter();targets={}
    for f in FAMILIES:
        row=n11['numerical'][BASE][f];stats=row['stats']
        p=Counter(prefill_shape(e) for e in row['audit']['prefills'] if prefill_shape(e) not in old_prefill)
        v=Counter(tuple(e['key']) for e in stats['f9_verify_events'] if not e['graph'])
        if sum(p.values())!=stats['prefill_graph_fallback_calls'] or sum(v.values())!=stats['f9_actual_eager_verify_calls'] or set(v)&old_verify:
            raise ValueError('Archived eager dispatch mismatch')
        missing_p.update(p);missing_v.update(v)
        for k in p:targets.setdefault(prefill_key(k),{})[f]=1
        for k,n in v.items():targets.setdefault(name('verify',k),{})[f]=min(2,n)
        counts[f]=dict(prefill_calls=stats['prefill_calls'],verify_calls=stats['verify_calls'],
            q1_calls=stats['graph_decode_calls'],new_prefill_calls=sum(p.values()),new_verify_calls=sum(v.values()))
    if not missing_p or not missing_v or len(missing_p)>MAX_ADDED_PREFILLS or len(missing_v)>MAX_ADDED_VERIFY:
        raise ValueError('Unexpected F.11 closure plan size')
    evidence={}
    for k,c in missing_p.items():
        if not eligible_shape(k):raise ValueError('Unsupported prefill shape')
        d=n11['selection']['decisions'][prefill_key(k)]
        if not d['exact'] or d['median_gain_ms'] < -MAX_SHAPE_REGRESSION_MS or d['median_event_gain_ms'] < -MAX_SHAPE_REGRESSION_MS:
            raise ValueError('Prefill lacks exact/bounded archive evidence')
        evidence[prefill_key(k)]=dict(source='F.11',calls=c,decision=d)
    prior_decisions={tuple(d['key']):d for d in n9['selection']['decisions'] if d['kind']=='verify'}
    for k,c in missing_v.items():
        d=prior_decisions[k]
        if not d['exact'] or d['median_gain_ms'] < -MAX_SHAPE_REGRESSION_MS or d['median_event_gain_ms'] < -MAX_SHAPE_REGRESSION_MS:
            raise ValueError('Verification lacks exact/bounded archive evidence')
        evidence[name('verify',k)]=dict(source='F.9',calls=c,decision=d)
    folded=selected['folded'];base=n11['base_selection']
    qkeys=sorted(base['q1_keys']);gkeys=sorted(map(tuple,base['group_keys']))
    # Static F.10 route signatures remain present even if their graph is retired.
    retired_q=[k for k in qkeys if folded.get(label('q1',k))=='uniform:'+str(k)]
    retired_g=[k for k in gkeys if folded.get(label('group',k))=='uniform:800']
    if set(retired_q)!=set(qkeys) or set(retired_g)!=set(gkeys):
        raise ValueError('Cannot retire every F.10 capture with this folded map')
    if any(k not in ('uniform:256','uniform:544','uniform:800') for k in folded.values()):
        raise ValueError('Unexpected folded capture layout')
    return dict(base_prefills=[list(k) for k in porder],
        base_verify=[list(k) for k in vorder],
        added_prefills=[list(k) for k in sorted(missing_p)],
        added_verify=[list(k) for k in sorted(missing_v)],
        prefills=[list(k) for k in (*porder,*sorted(missing_p))],
        verify=[list(k) for k in (*vorder,*sorted(missing_v))],
        folded=folded,folded_graphs=sorted(set(folded.values())),
        q1_keys=qkeys,group_keys=[list(k) for k in gkeys],
        retired_q1=retired_q,retired_groups=[list(k) for k in retired_g],
        legacy_capture_count=len(qkeys)+len(gkeys),counts=counts,archive_evidence=evidence,probe_state_targets=targets,
        expected_capture_count=len(old_prefill)+len(missing_p)+len(old_verify)+len(missing_v)+len(set(folded.values())))

def probe_summary(plan,records,minimum=4):
    expected={prefill_key(k) for k in plan['added_prefills']}|{name('verify',k) for k in plan['added_verify']}
    if set(records)!=expected:raise ValueError('Missing or extra current-state closure probes')
    out={}
    for k,r in records.items():
        states=r['states']
        required=max(minimum,8) if k==prefill_key(CRITICAL) else minimum
        if Counter(s['workload'] for s in states)!=plan['probe_state_targets'][k]:
            raise ValueError('Missing or extra real-state probe exposures')
        if not states or any(len(s['pairs'])<required or len(s['pairs'])%2 or any(p['order']!=list(probe_order(i)) for i,p in enumerate(s['pairs'])) for s in states):
            raise ValueError('Incomplete balanced closure probe')
        pairs=[p for s in states for p in s['pairs']]
        if not all(valid_number(p[a][m]) for p in pairs for a in ('reference','candidate') for m in ('wall_ms','event_ms')):
            raise ValueError('Invalid matched-state timing')
        gains=[p['reference']['wall_ms']-p['candidate']['wall_ms'] for p in pairs]
        events=[p['reference']['event_ms']-p['candidate']['event_ms'] for p in pairs]
        out[k]=dict(exact=all(all(s[t] for t in EXACT_FIELDS) for s in states),states=len(states),pairs=len(pairs),
            median_gain_ms=median(gains),median_event_gain_ms=median(events),p25_gain_ms=quantile(gains,.25),
            p90_gain_ms=quantile([p['reference']['wall_ms'] for p in pairs],.9)-quantile([p['candidate']['wall_ms'] for p in pairs],.9))
    # Timing is explicitly diagnostic here: the archive threshold admitted the
    # shapes, the full paired benchmark adjudicates median/tail regressions.
    return dict(passed=all(x['exact'] for x in out.values()),decisions=out)

def coverage(stats):
    return dict(prefill_calls=stats.get('prefill_calls',0),prefill_graph_calls=stats.get('prefill_graph_calls',0),
        verify_calls=stats.get('verify_calls',0),verify_graph_calls=stats.get('f9_verify_graph_calls',0),
        q1_calls=stats.get('graph_decode_calls',0),q1_optimized=stats.get('f11_optimized_q1_calls',0))

def full_coverage(c):
    return c['prefill_calls']>0 and c['q1_calls']>0 and c['verify_calls']>0 and (
        c['prefill_calls']==c['prefill_graph_calls'] and c['verify_calls']==c['verify_graph_calls'] and c['q1_calls']==c['q1_optimized'])

def numerical_gate(rows,refs,plan,inherited,stress,n11,probes):
    failures=[];actual_p=set();actual_v=set();folded=set();recovery=[];family_coverage={}
    for f,r in rows.items():
        if not exact_trial(r,refs[f]) or not r.get('f12_checks') or not all(r['f12_checks'].values()):failures.append(f)
        s=r.get('stats',{})
        actual_p.update(prefill_shape(e) for e in s.get('prefill_graph_events',[]))
        actual_v.update(tuple(e['key']) for e in s.get('f9_verify_events',[]) if e['graph'])
        folded.update(e['f11_route'] for e in s.get('f9_q1_events',[]) if e.get('f11_folded'))
        for k in RECOVERY:
            delta=s.get(k,0)-n11['numerical'][BASE][f]['stats'][k]
            if delta>0:recovery.append(dict(workload=f,metric=k,delta=delta))
        if f in FAMILIES:family_coverage[f]=coverage(s)
    exposure=actual_p==set(map(tuple,plan['prefills'])) and actual_v==set(map(tuple,plan['verify'])) and folded==set(plan['folded'])
    expected_stress=set(n11['stress'][BASE])
    fixed_ok=set(stress)==expected_stress and all(r.get('exact') and r.get('checks') and all(r['checks'].values()) and
        set(r['recovery_deltas'])==set(RECOVERY) and all(x<=0 for x in r['recovery_deltas'].values()) for r in stress.values())
    family_ok=set(family_coverage)==set(FAMILIES) and all(full_coverage(c) for c in family_coverage.values())
    inherited_ok=all(inherited.get(k) for k in ('passed','tie_targets_exact','q1_tie_exposure','all_selected_shapes_exercised','verify_tie_exposure_ok','numerical_recovery_ok','stress_qualification_ok'))
    return dict(passed=set(rows)==set(refs) and not failures and not recovery and exposure and fixed_ok and family_ok and inherited_ok and probes['passed'],
        failed_workloads=failures,passed_workloads=len(rows)-len(failures),selected_shapes_exercised=exposure,
        actual_prefills=[list(k) for k in sorted(actual_p)],actual_verify=[list(k) for k in sorted(actual_v)],
        actual_folded_routes=sorted(folded),family_coverage=family_coverage,full_family_coverage=family_ok,
        numerical_recovery_ok=not recovery,recovery_regressions=recovery,fixed_stress_exact=fixed_ok,inherited=inherited,
        expected_capture_count=plan['expected_capture_count'])

def order_for_round(i):
    return [ARMS[j] for j in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[i%4]]

def memory_summary(rows,refs,residency,candidate=CANDIDATE):
    checks=[]
    for f in FAMILIES:
        r=rows.get(f,{})
        if not all(exact_trial(r.get(v,{}),refs[f]) for v in (FROZEN,BASE,candidate)):continue
        for ref in (FROZEN,BASE):
            a=r[candidate]['metrics']['peak_allocated_mib']-r[ref]['metrics']['peak_allocated_mib']
            b=r[candidate]['gpu_telemetry']['peak_reserved_mib']-r[ref]['gpu_telemetry']['peak_reserved_mib']
            checks.append(dict(workload=f,reference=ref,allocated_delta_mib=a,reserved_delta_mib=b,passed=max(a,b)<=MEMORY_CAP))
    def loss(v):
        r=residency[v];return r['before_capture']['device_free_mib']-r['after_capture']['device_free_mib']
    valid=set(residency)=={FROZEN,BASE,candidate} and all(
        valid_number(r[k]['device_free_mib']) and valid_number(r[k]['device_total_mib'])
        for r in residency.values() for k in ('before_capture','after_capture','after_teardown'))
    device={}
    if valid:
        device={v:dict(capture_device_delta_mib=loss(v),before_capture=r['before_capture'],after_capture=r['after_capture'],
            after_teardown=r['after_teardown'],graph_count=r['graph_count']) for v,r in residency.items()}
        device['candidate_vs_f11_capture_delta_mib']=loss(candidate)-loss(BASE)
        device['candidate_vs_frozen_capture_delta_mib']=loss(candidate)-loss(FROZEN)
        device['candidate_vs_f11_resident_free_delta_mib']=residency[BASE]['after_capture']['device_free_mib']-residency[candidate]['after_capture']['device_free_mib']
    return dict(complete=len(checks)==6 and valid,passed=len(checks)==6 and valid and all(c['passed'] for c in checks),
        comparisons=checks,device_residency=device,device_measurement_complete=valid,
        device_note='Independent fresh subprocesses; global device-free deltas reported separately, existing +32 MiB gate remains allocated/reserved.')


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
                  'f7_prefill_cuda_event_ms','prefill_graph_fallback_calls','f9_actual_eager_verify_calls','f9_verify_graph_wall_ms','f9_actual_eager_verify_wall_ms','total_target_forwards'):
            execution.append(dict(workload=f,metric=k,medians={a:median(r['arms'][a]['stats'].get(k,0) for r in group) for a in ARMS}))
    direct=[c for c in comparisons if c['candidate']==candidate]
    target_spec={('burst','p95_ttft_ms'):10,('burst','makespan_ms'):18,
                 ('pressure','makespan_ms'):15,('pressure','p95_worst_gap_ms'):10}
    targets=[dict(workload=c['workload'],metric=c['metric'],target_percent=target_spec[(c['workload'],c['metric'])],
             passed=c['gain_percent']>=target_spec[(c['workload'],c['metric'])] and c['clear_incremental_win'])
        for c in direct if c['reference']==FROZEN and (c['workload'],c['metric']) in target_spec]
    inc=[c for c in direct if c['reference']==BASE and c['metric']=='makespan_ms']
    decode_coverage=[(sum(r['arms'][a]['stats'].get('f11_optimized_q1_calls',0) for r in group for a in (A,B)),
               sum(r['arms'][a]['stats'].get('graph_decode_calls',0) for r in group for a in (A,B))) for group in rounds.values()]
    optimized=sum(a for a,b in decode_coverage); calls=sum(b for a,b in decode_coverage); fraction=optimized/max(1,calls)
    flags=dict(timed_exact=all(exact.values()),host_controls_ok=host,aa_passed=all(x['stable'] for x in aa.values()),
        pressure_gap_goal=all(c['candidate_ms']<=85. for c in direct if c['reference']==FROZEN and c['workload']=='pressure' and c['metric']=='p95_worst_gap_ms'),
        cold_makespan_no_regression=all(c['paired_gain_ms']>=0 for c in direct if c['reference']==FROZEN and c['workload']=='cold-no-prefix' and c['metric']=='makespan_ms'),
        target_passed=len(targets)==4 and all(t['passed'] for t in targets),
        incremental_makespan_win=any(c['clear_incremental_win'] for c in inc),
        nonregression=all(c['nonregression'] for c in direct if not (c['reference']==FROZEN and c['workload']=='cold-no-prefix' and c['metric']=='p95_ttft_ms')),recovery_ok=all(x['passed'] for x in recovery),
        memory_ok=memory['complete'] and memory['passed'],decode_coverage_ok=fraction>=.98,
        numerical_ok=gate['passed'],numerical_recovery_ok=gate['numerical_recovery_ok'] and gate['inherited']['numerical_recovery_ok'],
        all_selected_shapes_exercised=gate['selected_shapes_exercised'],
        stress_qualification_ok=gate['inherited']['stress_qualification_ok'],
        tie_exposure_ok=gate['inherited']['q1_tie_exposure'] and gate['inherited']['verify_tie_exposure_ok'])
    actual_coverage={f:[coverage(r['arms'][a]['stats']) for r in group for a in (A,B)] for f,group in rounds.items()}
    flags['complete_graph_coverage']=all(full_coverage(c) for rows in actual_coverage.values() for c in rows)
    flags['fixed_stress_ok']=gate['fixed_stress_exact']
    flags['compact_bank_ok']=memory.get('device_residency',{}).get(candidate,{}).get('graph_count',0)==gate['expected_capture_count']
    # Coverage closure targets reproducibility, not a new minimum incremental speedup.
    # Retain prior nonregression and absolute targets; report incremental wins.
    diagnostic_incremental=flags.pop('incremental_makespan_win')
    eligible=all(flags.values())
    return dict(complete=True,qualified=eligible,auto_promoted=False,decision='review-f12-candidate' if eligible else
        'benchmark-complete-target-or-gate-not-met',candidate=candidate,**flags,aa=aa,exact_by_arm=exact,
        optimized_q1_calls=optimized,total_q1_calls=calls,optimized_q1_fraction=fraction,targets=targets,
        comparisons=comparisons,recovery=recovery,execution=execution,memory=memory,
        incremental_makespan_win=diagnostic_incremental,incremental_win_required=False,actual_coverage=actual_coverage,
        structural_cold_ttft_exception='Cold/no-prefix TTFT vs frozen is reported, but not a promotion gate because canonical chunking is mandatory; TTFT vs F.11 remains gated.')
