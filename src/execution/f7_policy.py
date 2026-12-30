"""F.7 deterministic capture selection and deadline policy (no GPU imports)."""
from collections import Counter
from dataclasses import dataclass
from statistics import median

from phase_f6_policy import GRAPH, shape_name
from src.execution.f5r_policy import FAMILIES, exact_trial, metric_keys, quantile, valid_number
from src.execution.f5s_policy import FROZEN, case_labels

SELECTIVE = 'phase-f7-selective-graph'
BUDGETED = 'phase-f7-budgeted'
BUDGETED_A, BUDGETED_B = BUDGETED+'-a', BUDGETED+'-b'
VARIANTS = (SELECTIVE, BUDGETED)
ARMS = (FROZEN, GRAPH, SELECTIVE, BUDGETED_A, BUDGETED_B)
GAP_BUDGET_MS = 95.
Q1_FLOOR_MS = 35.
SAFETY_MS = 4.
PREFIX_RESERVE_MS = 2.
MIN_SHAPE_GAIN_MS = 3.
MEMORY_CAP_MIB = 32.
TARGET_GAIN = .10


def eligible_shape(key, max_length=840):
    if not isinstance(key, (tuple, list)) or len(key) != 3:
        return False
    old, q, final = key
    return (type(old) is int and type(q) is int and type(final) is bool and
            old >= 0 and old+q <= max_length and (q == 128 or (final and q in (16, 112))))


def candidate_plan(numerical, max_length=840):
    counts = Counter()
    for label in case_labels():
        counts.update((e['old'], e['chunk'], e['final']) for e in numerical[label]['audit']['prefills']
                      if eligible_shape((e['old'], e['chunk'], e['final']), max_length))
    keys = sorted(counts, key=lambda k: (-counts[k], k))
    return dict(keys=[list(k) for k in keys], observed_counts={shape_name(k):counts[k] for k in keys})


def select_shapes(probe, min_gain=MIN_SHAPE_GAIN_MS):
    """Keep only bitwise-exact shapes with repeated matched-state wins."""
    keys=[]; costs={}; decisions=[]
    for row in probe:
        key=tuple(row['key']); pairs=row['timings']
        if not eligible_shape(key) or len(pairs)<3:
            raise ValueError('Incomplete candidate shape probe')
        gains=[p['eager']['wall_ms']-p['graph']['wall_ms'] for p in pairs]
        if not all(valid_number(p[a][m]) for p in pairs for a in ('eager','graph')
                   for m in ('wall_ms','cuda_event_ms')):
            raise ValueError('Invalid shape timing')
        cost=max(quantile([p['graph']['wall_ms'] for p in pairs],.9),
                 quantile([p['graph']['cuda_event_ms'] for p in pairs],.9))
        required=('exact_token','exact_k','exact_v','neighbor_k_unchanged','neighbor_v_unchanged','logical_length','output_owned')
        exact=bool(row['exact'] and len(row['checks'])==2 and
                   all(all(check.get(k) is True for k in required) for check in row['checks']) and
                   all(p['eager']['token']==p['graph']['token'] for p in pairs))
        win=median(gains)>=min_gain and 3*sum(g>0 for g in gains)>=2*len(gains)
        selected=bool(exact and win)
        decisions.append(dict(key=list(key),selected=selected,exact=exact,median_gain_ms=median(gains),
                              positive_pairs=sum(g>0 for g in gains),graph_p90_ms=cost,
                              reason='selected' if selected else 'inexact' if not exact else 'insufficient-gain'))
        if selected:
            keys.append(list(key)); costs[shape_name(key)]=cost
    return dict(keys=keys,costs_ms=costs,decisions=decisions)


def peek_prefix_tokens(children, block_size, prompt):
    """Read-only equivalent of match; leave at least one uncached token."""
    parent=-1; matched=0
    for start in range(0, ((len(prompt)-1)//block_size)*block_size, block_size):
        parent=children.get((parent,tuple(prompt[start:start+block_size])))
        if parent is None: break
        matched+=block_size
    return matched


@dataclass(frozen=True)
class Segment:
    request_id: str
    old: int
    chunk: int
    final: bool
    canonical_cold: bool

    @property
    def key(self): return (self.old,self.chunk,self.final)


def pair_decision(first, second, *, active_rows, age_ms, pending_first_ms, second_ms, q1_ms,
                  speculative=False, rechecked=False, budget_ms=GAP_BUDGET_MS):
    """Do not alter per-segment arithmetic or skip the FIFO head.

    Pending first work is charged in full when not yet complete. No sync
    solely to make a scheduling decision. Newly emitted rows count as active.
    """
    if speculative or rechecked: return 'verify-or-recheck', None
    if second is None: return 'no-unfinished', None
    if second.request_id==first.request_id:
        if not (first.canonical_cold and second.canonical_cold and not first.final and
                first.chunk==second.chunk==128 and second.old==first.old+first.chunk):
            return 'same-request-ineligible', None
    elif not (first.final and second.final and first.chunk<=128 and second.chunk<=128):
        return 'cross-request-ineligible', None
    if first.chunk+second.chunk>(256 if active_rows else 512): return 'token-budget', None
    if not all(valid_number(x) for x in (pending_first_ms,second_ms,q1_ms,age_ms)):
        return 'unmeasured-shape-or-age', None
    if not active_rows: return 'accept-idle', None
    predicted=age_ms+pending_first_ms+second_ms+max(Q1_FLOOR_MS,q1_ms)+SAFETY_MS+PREFIX_RESERVE_MS
    return ('accept-active' if predicted<=budget_ms else 'deadline'), predicted


def order_for_round(i):
    # Four-arm Williams square; insert the identical budgeted arm adjacent,
    # alternating A/B chronology, reversed on the next four-round cycle.
    base=((FROZEN,GRAPH,BUDGETED_A,SELECTIVE),(GRAPH,SELECTIVE,FROZEN,BUDGETED_A),
          (SELECTIVE,BUDGETED_A,GRAPH,FROZEN),(BUDGETED_A,FROZEN,SELECTIVE,GRAPH))
    order=list(base[i%4]); j=order.index(BUDGETED_A)
    order.insert(j+int(((i%2)^(i//4%2))==0),BUDGETED_B)
    return order


def numerical_gate(rows,refs,ties):
    full=set(rows)==set(VARIANTS) and set(refs)==set(case_labels())
    failures={v:[k for k in case_labels() if not exact_trial(rows.get(v,{}).get(k,{}),refs.get(k))
                    or not rows.get(v,{}).get(k,{}).get('audit',{}).get('complete')]
              for v in VARIANTS}
    graph_calls={v:sum(r.get('stats',{}).get('prefill_graph_calls',0) for r in rows.get(v,{}).values()) for v in VARIANTS}
    pair_steps=sum(r.get('stats',{}).get('f7_pair_steps',0) for r in rows.get(BUDGETED,{}).values())
    exact={v:bool(full and set(rows[v])==set(refs) and not failures[v] and graph_calls[v]>0
                 and len(ties.get(v,[]))==20 and all(t['exact'] for t in ties[v])) for v in VARIANTS}
    return dict(passed=all(exact.values()),exact=exact,failed_workloads=failures,graph_calls=graph_calls,
                budgeted_pair_steps=pair_steps)


def benchmark_summary(rounds,refs,memory,qualified):
    """Always show gains, even if same-arm jitter blocks promotion."""
    from phase_f5s_benchmark import host_valid
    incomplete=dict(complete=False,decision='incomplete-benchmark',auto_promoted=False)
    if set(rounds)!=set(FAMILIES) or len({len(v) for v in rounds.values()})!=1: return incomplete
    n=len(rounds[FAMILIES[0]])
    if n<8 or n%8: return incomplete
    comparisons=[]; aa={}; exact={a:True for a in ARMS}; host_ok=True; mem=[]; recovery=[]; scheduling=[]
    for family,group in rounds.items():
        for i,r in enumerate(group):
            if r.get('order')!=order_for_round(i) or set(r.get('arms',{}))!=set(ARMS): return incomplete
            for arm,row in r['arms'].items():
                exact[arm] &= exact_trial(row,refs[family])
                host_ok &= host_valid(row)
        for key in metric_keys(family):
            vals=[tuple((r['arms'][a].get('metrics') or {}).get(key) for a in ARMS) for r in group]
            if not all(all(valid_number(x) for x in row) for row in vals): return incomplete
            ds=[a-b for _,_,_,a,b in vals]; mid=median((a+b)/2 for _,_,_,a,b in vals)
            p90=quantile(list(map(abs,ds)),.9); limit=max(5.,.015*mid); spread=max(10.,.05*mid)
            stable=abs(median(ds))<=limit and median(map(abs,ds))<=limit and p90<=spread
            band=max(5.,p90)
            aa[f'{family}:{key}']=dict(stable=stable,band_ms=band,p90_absolute_difference_ms=p90,
                median_signed_bias_ms=median(ds),median_absolute_difference_ms=median(map(abs,ds)),
                bias_limit_ms=limit,spread_limit_ms=spread,paired_differences_ms=ds)
            for candidate,indices in ((SELECTIVE,(2,)),(BUDGETED,(3,4))):
                references=((FROZEN,0),(GRAPH,1)) + (((SELECTIVE,2),) if candidate==BUDGETED else ())
                for ref,j in references:
                    base=median(v[j] for v in vals)
                    new=[sum(v[k] for k in indices)/len(indices) for v in vals]
                    gains=[v[j]-x for v,x in zip(vals,new)]
                    gain=median(gains); wins=sum(v[j]>max(v[k] for k in indices) for v in vals)
                    worst=max(max(v[k] for k in indices) for v in vals)-max(v[j] for v in vals)
                    comparisons.append(dict(workload=family,metric=key,candidate=candidate,reference=ref,
                        baseline_ms=base,candidate_ms=median(new),paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),
                        paired_gains_ms=gains,wins=wins,band_ms=band,worst_trial_delta_ms=worst,
                        nonregression=gain>=-band and (key!='p95_worst_gap_ms' or worst<=band),
                        beats_10_percent=gain>=max(band,TARGET_GAIN*base) and wins>=.75*n))
        # Both resident banks affect raw allocation; remove inactive allocated bytes only.
        a=memory['reference']['resident_allocated_mib']; b=memory['candidate']['resident_allocated_mib']
        inactive={FROZEN:a+b,GRAPH:b,SELECTIVE:a,BUDGETED_A:a,BUDGETED_B:a}
        peaks={}
        for arm in ARMS:
            raw=[(r['arms'][arm].get('metrics') or {}).get('peak_allocated_mib') for r in group]
            if not all(valid_number(v) for v in raw): return incomplete
            peaks[arm]=dict(raw=max(raw),corrected=max(raw)-inactive[arm])
        slack=max(0.,memory['candidate']['resident_reserved_mib']-b)
        for candidate,arms in ((SELECTIVE,(SELECTIVE,)),(BUDGETED,(BUDGETED_A,BUDGETED_B))):
            for ref in (FROZEN,GRAPH):
                delta=max(peaks[v]['corrected'] for v in arms)-peaks[ref]['corrected']
                mem.append(dict(workload=family,candidate=candidate,reference=ref,peaks=peaks,
                    allocated_delta_mib=delta,conservative_delta_mib=delta+slack,passed=delta+slack<=MEMORY_CAP_MIB))
            for key in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
                diffs=[max(r['arms'][v]['stats'].get(key,0) for v in arms)-r['arms'][GRAPH]['stats'].get(key,0) for r in group]
                recovery.append(dict(workload=family,candidate=candidate,metric=key,paired_deltas=diffs,passed=max(diffs)<=0))
        for key in ('steps','decode_calls','prefill_calls','total_target_forwards','prefix_copy_operations','f7_pair_steps',
                    'prefill_graph_calls','f7_q1_cuda_event_ms','f7_prefill_cuda_event_ms'):
            scheduling.append(dict(workload=family,metric=key,medians={a:median(r['arms'][a]['stats'].get(key,0) for r in group) for a in ARMS}))
    stable=all(v['stable'] for v in aa.values())
    # Selective is a performance/control arm: only budgeted has same-arm A/A.
    targets=[c for c in comparisons if c['candidate']==BUDGETED and c['reference']==FROZEN and
             (c['workload'],c['metric']) in (('burst','p95_ttft_ms'),('pressure','p95_worst_gap_ms'))]
    target_ok=len(targets)==2 and all(c['beats_10_percent'] for c in targets)
    nonreg=all(c['nonregression'] for c in comparisons if c['candidate']==BUDGETED)
    mem_ok=all(m['passed'] for m in mem if m['candidate']==BUDGETED)
    recovery_ok=all(m['passed'] for m in recovery if m['candidate']==BUDGETED)
    paired_execution=any(r['arms'][a]['stats'].get('f7_pair_steps',0)>0 for group in rounds.values()
                         for r in group for a in (BUDGETED_A,BUDGETED_B))
    eligible=bool(qualified and all(exact.values()) and host_ok and stable and target_ok and nonreg and mem_ok and recovery_ok and paired_execution)
    return dict(complete=True,decision='review-f7-budgeted' if eligible else 'benchmark-complete-target-or-gate-not-met',
                auto_promoted=False,qualified=eligible,timed_exact=exact,host_controls_ok=host_ok,aa_passed=stable,
                aa=aa,target_10_percent_both=target_ok,nonregression=nonreg,memory_ok=mem_ok,recovery_ok=recovery_ok,
                paired_execution_observed=paired_execution,
                comparisons=comparisons,memory=mem,recovery=recovery,scheduling=scheduling)
