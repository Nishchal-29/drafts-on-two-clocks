"""Fail-closed, CPU-only F.5R stage and performance rules."""
from math import floor, isfinite
from statistics import median

from src.execution.f5_policy import FROZEN, LOGITS, COLD, COMBINED, MEMORY_ALLOWANCE_MIB
from src.execution.phase_f_config import SEEDS
from src.execution.f41_policy import STRESS_SEEDS

FAMILIES=('burst','pressure','cold-no-prefix')
AA_PAIRS=8
TRIALS=8
COOLDOWN_S=1.5


def case_labels():
    return ('canary','burst','pressure',*(f'{w}-seed{s}' for s in (*SEEDS,*STRESS_SEEDS)
        for w in ('burst','pressure')),'burst-prefix-boundary','cold-no-prefix')


def metric_keys(family):
    return ('p95_ttft_ms','makespan_ms','p95_worst_gap_ms') if family=='pressure' else ('p95_ttft_ms','makespan_ms')


def exact_trial(row,reference):
    return bool(row.get('exact') and not row.get('errors') and row.get('result',{}).get('token_ids')==reference)


def numerical_summary(report):
    labels=case_labels(); names=report.get('variants',[]); groups=report.get('workloads',{}); refs=report.get('oracle_token_ids',{})
    valid_names=list(names) in ([FROZEN,LOGITS],[FROZEN,LOGITS,COLD,COMBINED])
    complete=bool(valid_names and set(groups)==set(refs)==set(labels) and all(refs[k] for k in labels) and
                  all(set(groups[k])==set(names) for k in labels) and report.get('pinned_canary_exact') and report.get('oracle_ties_exact'))
    exact={}; failures={}
    for v in names:
        bad=[]
        for label in labels:
            row=groups.get(label,{}).get(v,{})
            if not exact_trial(row,refs.get(label)) or not row.get('audit',{}).get('complete'):
                bad.append(label)
        exact[v]=bool(complete and not bad); failures[v]=bad
    cold_go=bool(exact.get(COLD) and exact.get(COMBINED))
    bench=[]
    if exact.get(FROZEN):
        if exact.get(LOGITS): bench=[FROZEN,LOGITS]
        if cold_go:
            # If standalone logits is inexact, do not promote a combined
            # path whose incremental comparison cannot be established.
            bench=[FROZEN,LOGITS,COLD,COMBINED] if exact.get(LOGITS) else [FROZEN,COLD]
    decision=('benchmark-four-way' if len(bench)==4 else 'benchmark-logits-only' if bench==[FROZEN,LOGITS]
              else 'benchmark-cold-only' if bench==[FROZEN,COLD] else 'blocked-baseline-inexact' if complete and not exact.get(FROZEN)
              else 'no-exact-candidate' if complete else 'blocked-incomplete')
    return dict(complete=complete,exact=exact,failed_workloads=failures,benchmark_variants=bench,
                cold_family_qualified=cold_go,decision=decision,auto_promoted=False)


def balanced_orders(variants,count=TRIALS):
    """Williams four-arm order: every variant each position, every ordered
    adjacent pair once per four rounds. Reverse AB/BA for two variants."""
    names=tuple(variants)
    if len(names)==4:
        base=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    elif len(names)==2: base=((0,1),(1,0))
    else: raise ValueError('Need 2 or 4 benchmark variants')
    if len(set(names))!=len(names) or count<8 or count%len(base): raise ValueError('Require complete balanced cycles')
    return [[names[j] for j in base[i%len(base)]] for i in range(count)]


def quantile(values,p):
    """Linear empirical quantile, not the nearest-rank maximum at n=8."""
    xs=sorted(values)
    if not xs or not 0<=p<=1: raise ValueError('Invalid quantile')
    h=(len(xs)-1)*p; i=floor(h)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(h-i)


def valid_number(x):
    return type(x) in (int,float) and isfinite(x) and x>=0


def calibration(pairs,count=AA_PAIRS):
    out={}; complete=set(pairs)==set(FAMILIES) and count>=8 and count%2==0
    for family in FAMILIES:
        rs=pairs.get(family,[])
        if len(rs)!=count or not all(v.get('order')==(['a','b'] if i%2==0 else ['b','a']) and
                                     all(v.get(a,{}).get('exact') for a in ('a','b')) for i,v in enumerate(rs)):
            complete=False; continue
        for key in metric_keys(family):
            vals=[(v['a'].get('metrics',{}).get(key),v['b'].get('metrics',{}).get(key)) for v in rs]
            if not all(valid_number(x) and valid_number(y) for x,y in vals): complete=False; continue
            m=median((x+y)/2 for x,y in vals); ds=[x-y for x,y in vals]; abs_ds=list(map(abs,ds))
            bias=median(ds); typical=median(abs_ds); p90=quantile(abs_ds,.90); p95=quantile(abs_ds,.95)
            limit=max(5.,.015*m); spread_limit=max(10.,.05*m)
            stable=abs(bias)<=limit and typical<=limit and p90<=spread_limit
            out[f'{family}:{key}']=dict(baseline_ms=m,median_signed_bias_ms=bias,median_absolute_difference_ms=typical,
                p90_absolute_difference_ms=p90,p95_absolute_difference_ms=p95,max_absolute_difference_ms=max(abs_ds),
                bias_limit_ms=limit,spread_limit_ms=spread_limit,band_ms=max(5.,min(p90,limit)),stable=stable,
                paired_differences_ms=ds,first_minus_second_ms=[d if i%2==0 else -d for i,d in enumerate(ds)])
    return dict(complete=bool(complete),passed=bool(complete and len(out)==7 and all(v['stable'] for v in out.values())),metrics=out)


def compare(groups,cal,reference,candidate,*,incremental=False,trial_count=TRIALS):
    comparisons=[]; wins=[]; nonregression=True; recheck_ok=True; exposure=0
    if not cal.get('passed'):
        return dict(reference=reference,candidate=candidate,eligible=False,reason='unstable calibration',comparisons=[])
    for family in FAMILIES:
        a=groups.get(family,{}).get(reference,[]); b=groups.get(family,{}).get(candidate,[])
        if len(a)!=trial_count or len(b)!=trial_count or not all(r.get('exact') and not r.get('errors') and r.get('metrics') for r in a+b):
            return dict(reference=reference,candidate=candidate,eligible=False,reason=f'incomplete or inexact {family}',comparisons=comparisons)
        for key in metric_keys(family):
            vs=[(x['metrics'].get(key),y['metrics'].get(key)) for x,y in zip(a,b)]
            if not all(valid_number(x) and valid_number(y) for x,y in vs):
                return dict(reference=reference,candidate=candidate,eligible=False,reason=f'invalid metric {family}:{key}',comparisons=comparisons)
            base=median(x for x,y in vs); gains=[x-y for x,y in vs]; gain=median(gains)
            band=cal['metrics'][f'{family}:{key}']['band_ms']; passed=gain>=-band
            worst_delta=max(y for x,y in vs)-max(x for x,y in vs)
            if key=='p95_worst_gap_ms': passed &= worst_delta<=band
            nonregression &= passed
            need=band if incremental else max(band,.05*base)
            positive=sum(g>0 for g in gains); win=key!='makespan_ms' and gain>=need and positive>=.75*trial_count
            if win: wins.append(f'{family}:{key}')
            comparisons.append(dict(workload=family,metric=key,baseline_ms=base,candidate_ms=median(y for x,y in vs),
                paired_gain_ms=gain,gain_percent=100*gain/max(base,.001),paired_gains_ms=gains,positive_pairs=positive,
                p10_gain_ms=quantile(gains,.10),p90_gain_ms=quantile(gains,.90),worst_trial_delta_ms=worst_delta,
                band_ms=band,required_gain_ms=need,passed=bool(passed),primary_win=bool(win)))
        peaks=[r['metrics'].get('peak_allocated_mib') for r in a+b]
        if not all(valid_number(x) for x in peaks): return dict(reference=reference,candidate=candidate,eligible=False,reason='invalid memory',comparisons=comparisons)
        delta=max(peaks[trial_count:])-max(peaks[:trial_count]); nonregression &= delta<=MEMORY_ALLOWANCE_MIB
        comparisons.append(dict(workload=family,metric='peak_allocated_mib',delta_mib=delta,passed=delta<=MEMORY_ALLOWANCE_MIB))
        for key in ('q1_recheck_calls','q1_recheck_rows'):
            vals=[(x.get('stats',{}).get(key),y.get('stats',{}).get(key)) for x,y in zip(a,b)]
            if not all(valid_number(x) and valid_number(y) for x,y in vals): return dict(reference=reference,candidate=candidate,eligible=False,reason=f'missing {key}',comparisons=comparisons)
            delta=median(y-x for x,y in vals); passed=delta<=0
            if candidate in (COLD,COMBINED): recheck_ok &= passed
            comparisons.append(dict(workload=family,metric=key,median_delta=delta,paired_deltas=[y-x for x,y in vals],passed=passed))
        if family=='cold-no-prefix': exposure=sum(r.get('cold_changed_prefills',0) for r in b)
    ok=bool(nonregression and recheck_ok and wins and (candidate not in (COLD,COMBINED) or exposure>0))
    return dict(reference=reference,candidate=candidate,eligible=ok,nonregression=bool(nonregression),
                recheck_noninflation=bool(recheck_ok),primary_wins=wins,cold_changed_prefills=exposure,comparisons=comparisons)


def benchmark_summary(report,numerical):
    names=numerical.get('benchmark_variants',[]); count=report.get('settings',{}).get('trials',0)
    groups=report.get('workloads',{}); cal=report.get('calibration',{})
    complete=bool(numerical.get('complete') and names and report.get('variants')==names and count>=8 and
        set(groups)==set(FAMILIES) and all(set(groups[f])==set(names) and all(len(groups[f][v])==count for v in names) for f in FAMILIES) and
        all(report.get('orders',{}).get(f)==balanced_orders(names,count) for f in FAMILIES))
    if not complete or not cal.get('passed'):
        return dict(complete=False,auto_promoted=False,decision='repeat-noisy-calibration' if not cal.get('passed') else 'blocked-incomplete',screens=[],recommended_variant=None)
    timed_failures={v:[f for f in FAMILIES if not all(r.get('exact') and not r.get('errors') for r in groups[f][v])] for v in names}
    timed_exact={v:not labels for v,labels in timed_failures.items()}
    screens=[compare(groups,cal,FROZEN,v,trial_count=count) for v in names if v!=FROZEN]
    by={s['candidate']:s for s in screens}; incremental=None
    if COMBINED in names and LOGITS in names: incremental=compare(groups,cal,LOGITS,COMBINED,incremental=True,trial_count=count)
    cold_names=[v for v in names if v in (COLD,COMBINED)]
    cold_timed_ok=bool(cold_names and all(timed_exact[v] for v in cold_names))
    # Extra numerical complexity must earn its keep above selective logits.
    selected=(COMBINED if cold_timed_ok and by.get(COMBINED,{}).get('eligible') and incremental and incremental['eligible'] else
              LOGITS if by.get(LOGITS,{}).get('eligible') else COLD if cold_timed_ok and by.get(COLD,{}).get('eligible') else FROZEN)
    if not timed_exact[FROZEN]: selected=None
    return dict(complete=True,screens=screens,combined_vs_logits=incremental,recommended_variant=selected,
                timed_exact=timed_exact,timed_failed_workloads=timed_failures,cold_family_timed_exact=cold_timed_ok,
                decision='blocked-timed-baseline-inexact' if selected is None else 'review-qualified-variant' if selected!=FROZEN else 'retain-frozen-baseline',auto_promoted=False)
