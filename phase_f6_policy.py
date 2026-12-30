"""F.6 CPU-only capture-plan and end-to-end decision rules."""
from collections import Counter
from statistics import median

from src.execution.f5r_policy import FAMILIES, exact_trial, metric_keys, quantile, valid_number
from src.execution.f5s_policy import CANONICAL, FROZEN, case_labels

GRAPH = 'phase-f6-graph-logits'
GRAPH_A, GRAPH_B = GRAPH+'-a', GRAPH+'-b'
ARMS = (FROZEN, CANONICAL, GRAPH_A, GRAPH_B)
HOT_CHUNKS = (128, 240, 256)
MEMORY_CAP_MIB = 32.
TARGET_GAIN = .10
STRETCH_GAIN = .15
MIN_COVERAGE = {'burst': .60, 'pressure': .75, 'cold-no-prefix': .90}


def eligible_shape(key, max_length=840):
    if not isinstance(key, (list, tuple)) or len(key) != 3:
        return False
    old, chunk, final = key
    return (type(old) is int and type(chunk) is int and type(final) is bool and
            old >= 0 and chunk in HOT_CHUNKS and old+chunk <= max_length)


def shape_name(key):
    old, q, final = key
    return f'{old}:{q}:{"final" if final else "intermediate"}'


def capture_plan(checkpoint, max_length=840):
    """Offline prewarm from verified actual traces, not request-specific dispatch."""
    counts = Counter()
    exposure = {}
    for label in case_labels():
        events = checkpoint['workloads'][label][CANONICAL]['audit']['prefills']
        keys = [(r['old'], r['chunk'], r['final']) for r in events]
        chosen = [k for k in keys if eligible_shape(k, max_length)]
        counts.update(chosen)
        exposure[label] = dict(expected_graph_calls=len(chosen), prefill_calls=len(keys),
                               expected_fraction=len(chosen)/max(1,len(keys)))
    # Shapes descending by counts, so common shapes are warmed first. All
    # eligible observed shapes included; no padding or truncation to fit.
    keys = sorted(counts, key=lambda k: (-counts[k], k))
    return dict(keys=[list(k) for k in keys], hits={shape_name(k):counts[k] for k in keys}, exposure=exposure)


def order_for_round(i):
    # Williams square: each arm in every position; every adjacency balanced.
    orders = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    return [ARMS[j] for j in orders[i%4]]


def numerical_gate(rows, refs, probe):
    failures = [label for label in case_labels() if not exact_trial(rows.get(label,{}),refs.get(label))]
    full = set(rows)==set(refs)==set(case_labels())
    exposure = {label:rows.get(label,{}).get('stats',{}).get('prefill_graph_calls',0) for label in case_labels()}
    total = sum(exposure.values())
    probe_ok = bool(probe and all(x.get('exact') for x in probe))
    complete = bool(full and probe_ok and not failures and total>0)
    return dict(passed=complete, full_matrix=full, probe_exact=probe_ok,
                passed_workloads=len(rows)-sum(k in rows for k in failures), failed_workloads=failures,
                graph_calls=total, graph_calls_by_workload=exposure)


def _metrics(row):
    return row.get('metrics') or {}


def benchmark_summary(rounds, refs, resident_allocated_mib, reserved_slack_mib=0.):
    """Never suppress timed comparisons because A/A was noisy.

    A/B are the identical graph engine, interleaved with both references.
    Use their mean for matched gains; both count for exactness, worst gap,
    peak VRAM and positive-round checks. The A/A noise band is not loosened
    after seeing candidate performance. A noisy result is still informative
    but cannot qualify for promotion.
    """
    from phase_f5s_benchmark import host_valid
    if set(rounds)!=set(FAMILIES) or len({len(v) for v in rounds.values()})!=1:
        return dict(complete=False, decision='incomplete-benchmark', auto_promoted=False)
    n = len(rounds[FAMILIES[0]])
    if n<8 or n%4:
        return dict(complete=False, decision='incomplete-benchmark', auto_promoted=False)
    all_rows=[]; exact=True; host_ok=True; coverage_ok=True; aa={}; comparisons=[]
    for family, group in rounds.items():
        for i, r in enumerate(group):
            if r.get('order')!=order_for_round(i) or set(r.get('arms',{}))!=set(ARMS):
                return dict(complete=False,decision='incomplete-benchmark',auto_promoted=False)
            for v,row in r['arms'].items():
                all_rows.append(row)
                exact &= exact_trial(row,refs[family])
                host_ok &= host_valid(row)
                if v in (GRAPH_A,GRAPH_B):
                    stats=row.get('stats',{})
                    count=stats.get('prefill_calls',0)
                    coverage_ok &= count>0 and stats.get('prefill_graph_calls',0)/max(count,1)>=MIN_COVERAGE[family]
        for key in metric_keys(family):
            vals=[tuple(_metrics(r['arms'][v]).get(key) for v in ARMS) for r in group]
            if not all(all(valid_number(x) for x in row) for row in vals):
                return dict(complete=False, decision='invalid-metrics', auto_promoted=False, timed_exact=bool(exact))
            deltas=[a-b for _,_,a,b in vals]; abs_d=list(map(abs,deltas)); mid=median((a+b)/2 for _,_,a,b in vals)
            limit=max(5.,.015*mid); spread=max(10.,.05*mid); p90=quantile(abs_d,.90)
            stable=abs(median(deltas))<=limit and median(abs_d)<=limit and p90<=spread
            band=max(5.,p90)  # conservatively retain actual noise, not a clipped optimistic band
            aa[f'{family}:{key}']=dict(stable=stable,baseline_ms=mid,median_signed_bias_ms=median(deltas),
                median_absolute_difference_ms=median(abs_d),p90_absolute_difference_ms=p90,
                bias_limit_ms=limit,spread_limit_ms=spread,band_ms=band,paired_differences_ms=deltas)
            for j,reference in enumerate((FROZEN,CANONICAL)):
                base=median(v[j] for v in vals); paired=[v[j]-(v[2]+v[3])/2 for v in vals]; gain=median(paired)
                positive=sum(v[j]>max(v[2],v[3]) for v in vals)
                worst=max(max(v[2],v[3]) for v in vals)-max(v[j] for v in vals)
                passed=gain>=-band and (key!='p95_worst_gap_ms' or worst<=band)
                comparisons.append(dict(workload=family,reference=reference,metric=key,baseline_ms=base,
                    candidate_ms=mid,paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),
                    paired_gains_ms=paired,p10_gain_ms=quantile(paired,.1),both_candidate_arms_win_rounds=positive,
                    worst_trial_delta_ms=worst,band_ms=band,nonregression=bool(passed),
                    clear_win=gain>=max(band,.05*base) and positive>=.75*n,
                    beats_10_percent=gain>=max(band,TARGET_GAIN*base) and positive>=.75*n,
                    beats_15_percent=gain>=max(band,STRETCH_GAIN*base) and positive>=.75*n))
    memory=[]; rechecks=[]
    if not all(valid_number(_metrics(row).get('peak_allocated_mib')) for row in all_rows):
        return dict(complete=False,decision='invalid-memory',auto_promoted=False)
    for family,group in rounds.items():
        graphs=[r['arms'][v] for r in group for v in (GRAPH_A,GRAPH_B)]
        graph_peak=max(_metrics(r)['peak_allocated_mib'] for r in graphs)
        for reference in (FROZEN,CANONICAL):
            # Both controls run with an idle graph bank resident. Subtract its
            # measured *allocated* bytes only; do not report raw as standalone.
            baseline=max(_metrics(r['arms'][reference])['peak_allocated_mib'] for r in group)-resident_allocated_mib
            delta=graph_peak-baseline
            memory.append(dict(workload=family,reference=reference,baseline_corrected_peak_mib=baseline,
                candidate_raw_peak_mib=graph_peak,allocated_delta_mib=delta,
                conservative_delta_with_reserved_slack_mib=delta+reserved_slack_mib,
                passed=delta<=MEMORY_CAP_MIB and delta+reserved_slack_mib<=MEMORY_CAP_MIB))
        # Same canonical policy must not induce extra numerical recovery.
        for key in ('q1_recheck_calls','q1_recheck_rows','serial_target_calls'):
            diffs=[max(r['arms'][v]['stats'].get(key,0) for v in (GRAPH_A,GRAPH_B))-
                       r['arms'][CANONICAL]['stats'].get(key,0) for r in group]
            rechecks.append(dict(workload=family,key=key,paired_deltas=diffs,passed=max(diffs)<=0))
    targets=[r for r in comparisons if r['reference']==FROZEN and r['workload'] in ('burst','pressure') and r['metric']=='p95_ttft_ms']
    stable=all(x['stable'] for x in aa.values()); target_ok=len(targets)==2 and all(r['beats_10_percent'] for r in targets)
    nonreg=all(x['nonregression'] for x in comparisons); mem_ok=all(x['passed'] for x in memory)
    recovery_ok=all(x['passed'] for x in rechecks)
    qualified=bool(exact and host_ok and coverage_ok and stable and target_ok and nonreg and mem_ok and recovery_ok)
    decision=('review-f6-graph-logits' if qualified else 'blocked-timed-inexact' if not exact else
              'benchmark-complete-noisy' if not stable or not host_ok else 'benchmark-complete-target-not-met')
    return dict(complete=True, decision=decision, auto_promoted=False, qualified=qualified,
        timed_exact=bool(exact), host_controls_ok=bool(host_ok), coverage_ok=bool(coverage_ok),
        aa_passed=stable, aa=aa, target_10_percent_both=target_ok,
        stretch_15_percent_both=all(r['beats_15_percent'] for r in targets), nonregression=nonreg,
        memory_ok=mem_ok, recovery_ok=recovery_ok, comparisons=comparisons, memory=memory, recovery=rechecks)
