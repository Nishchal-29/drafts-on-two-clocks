"""Pure opt-in F.3R.5 experiment policies and reporting (no runtime oracle)."""
from math import isfinite
from statistics import median

LIMIT = .015625
GUARDS = ('all', 'positive', 'two-stage')
BLOCK_SIZES = (2, 4, 8, 16, 'all')


def guard_action(exposed, margin, policy, limit=LIMIT):
    if policy not in (*GUARDS, 'raw'):
        raise ValueError(policy)
    if not exposed or policy == 'raw':
        return 'accept'
    if not isfinite(margin) or margin < 0:
        return 'serial'
    if margin > limit:
        return 'accept'
    if margin == 0:
        return {'all':'serial','positive':'accept','two-stage':'recheck'}[policy]
    return 'serial'


def recheck_accept(fast, candidate, margin, limit=LIMIT):
    """Experimental agreement on the same tainted history, NOT a proof."""
    return fast == candidate and isfinite(margin) and (margin == 0 or margin > limit)


def history_blocks(count, n, width):
    """Consume committed history [count-1:n-1], leave final token for Q=1."""
    if not 1<=count<=n or (width!='all' and width not in BLOCK_SIZES):
        raise ValueError('Invalid history replay bounds')
    start=count-1;stop=n-1
    step=max(1,stop-start) if width=='all' else width
    return [(i,min(i+step,stop)) for i in range(start,stop,step)]


def classify_trace(trace, outputs, oracle):
    """Offline label only; later divergent prefixes are not comparable logits."""
    for event in trace:
        rid=event['request_id'];off=event['offset']
        reference=oracle[rid][off]
        same_prefix=outputs[rid][:off]==[x['token'] for x in oracle[rid][:off]]
        event.update(oracle=reference,comparable_prefix=same_prefix,
                     fast_matches_oracle=event['fast']['token']==reference['token'],
                     committed=outputs[rid][off] if off<len(outputs[rid]) else None)
    return trace


def trace_summary(cases, arm):
    bins={k:dict(rows=0,disagreements=0) for k in ('zero','positive_tight','wide','nonfinite')}
    excluded=0
    for c in cases:
        for e in c.get('arms',{}).get(arm,{}).get('trace',[]):
            if not e['exposed']:continue
            if not e['comparable_prefix']:
                excluded+=1;continue
            m=e['fast']['margin']
            bucket=('nonfinite' if not isinstance(m,(int,float)) or not isfinite(m) or m<0 else
                    'zero' if m==0 else 'positive_tight' if m<=LIMIT else 'wide')
            bins[bucket]['rows']+=1
            bins[bucket]['disagreements']+=int(not e['fast_matches_oracle'])
    return dict(bins=bins,excluded_divergent_prefix=excluded)


def valid_arm(a, *, blocks=False):
    ok=bool(a.get('exact') and a.get('trials_exact') and a.get('finite') and a.get('invariants')
            and not a.get('unresolved') and a.get('timing'))
    if blocks:
        accepted=[e for e in a.get('events',[]) if e.get('block',{}).get('accepted')]
        ok &= all(e['block'].get('serial_audit',{}).get('prefix_exact') and
                  e['block'].get('serial_audit',{}).get('prediction_exact') and
                  e['block'].get('serial_audit',{}).get('finite') for e in accepted)
        # Audit and timed paths must agree on the actual accepted-block count.
        # The audit is not used to steer timing decisions.
        if 'stats' in a:
            ok &= a['stats'].get('block_accepts')==len(accepted)
            ok &= all(t.get('stats',{}).get('block_accepts')==len(accepted) for t in a.get('trials',[]))
    return bool(ok)


def paired_gain(a,b,metric):
    x=a.get('timing',{}).get('samples',[])
    y=b.get('timing',{}).get('samples',[])
    if not x or len(x)!=len(y):
        return None
    gains=[z.get(metric) for z in x+y]
    if not all(isinstance(z,(int,float)) and isfinite(z) for z in gains):
        return None
    return median(v[metric]-u[metric] for u,v in zip(x,y,strict=True))


def guard_screen(cases, historical, expected_ids, *, fallback_tolerance=5., min_gain=15.):
    """Report true matched gains and reject missing/inexact evidence.

    Only predeclared small fallback-only jitter tolerance. Hybrid-selected
    cases retain zero tolerance. No production authorization.
    """
    complete=(len(cases)==len(expected_ids)>0 and {c['case_id'] for c in cases}==set(expected_ids)
              and all(c.get('complete') for c in cases)
              and len(historical)==2 and {c['case_id'] for c in historical}=={'drift-05','drift-12'}
              and all(c.get('complete') for c in historical))
    result={}
    historical_trace=trace_summary(historical,'legacy-hybrid-raw')
    zero_errors=historical_trace['bins']['zero']['disagreements']
    for group,arm in ((historical,'legacy-separate-raw'),(cases,'adaptive-raw'),
                      (cases,'separate-raw'),(historical,'adaptive-raw')):
        zero_errors+=trace_summary(group,arm)['bins']['zero']['disagreements']
    for policy in GUARDS:
        key='adaptive-'+policy;control='separate-'+policy
        hist=all(valid_arm(c['arms'].get(k,{})) for c in historical
                 for k in ('legacy-hybrid-'+policy,'legacy-separate-'+policy,key))
        numerical=all(valid_arm(c['arms'].get(k,{})) for c in cases for k in (key,control))
        records=[]
        for c in cases:
            arms=c['arms'];a=arms.get(key,{})
            b=arms.get('separate-raw',{});g=arms.get(control,{})
            gains={m:paired_gain(a,b,m) for m in ('full_ms','prompt_ms','worst_gap_ms')}
            guarded={m:paired_gain(a,g,m) for m in gains}
            records.append(dict(case_id=c['case_id'],hybrid=bool(a.get('hybrid_steps')),
                                raw=gains,guarded=guarded))
        timed=bool(records and all(v is not None for r in records for k in ('raw','guarded') for v in r[k].values()))
        active=[r for r in records if r['hybrid']]
        full=[r['raw']['full_ms'] for r in records] if timed else []
        active_full=[r['raw']['full_ms'] for r in active] if timed else []
        no_regression=bool(timed and all(v>=-(0 if r['hybrid'] else fallback_tolerance)
                           for r in records for k in ('raw','guarded') for v in r[k].values()))
        zero_safe=policy!='positive' or zero_errors==0
        result[policy]=dict(historical_exact=hist,validation_exact=numerical,zero_shortcut_not_disproved=zero_safe,
            hybrid_cases=len(active),all_timed=timed,median_gain_ms=median(full) if full else None,
            median_hybrid_gain_ms=median(active_full) if active_full else None,
            worst_gap_gain_ms=min(r['raw']['worst_gap_ms'] for r in records) if timed else None,
            no_regression=no_regression,pilot_pass=bool(complete and hist and numerical and zero_safe
                and no_regression and active_full and median(full)>=min_gain),paired_cases=records)
    return dict(complete=complete,zero_margin_raw_disagreements=zero_errors,policies=result,
                scheduler_authorized=False)


def select_block(cases, names):
    """Select only a faster empirically exact forced-recovery candidate.

    Require an actual accepted block and independent serial audit of every
    accepted repair; serial-only fallback cannot masquerade as acceleration.
    """
    scores={}
    if not cases or not all(c.get('complete') for c in cases):
        return dict(gains_ms={},selected=None)
    for name in names:
        arms=[c['arms'].get(name,{}) for c in cases]
        controls=[c['arms'].get('serial',{}) for c in cases]
        if not cases or not all(valid_arm(a,blocks=True) and valid_arm(b) for a,b in zip(arms,controls,strict=True)):
            continue
        accepted=sum(e.get('block',{}).get('accepted',False) for a in arms for e in a.get('events',[]))
        if not accepted:continue
        gains=[paired_gain(a,b,'full_ms') for a,b in zip(arms,controls,strict=True)]
        if any(g is None for g in gains):continue
        gain=sum(gains)
        if gain>0:scores[name]=gain
    return dict(gains_ms=scores,selected=max(scores,key=scores.get) if scores else None)
