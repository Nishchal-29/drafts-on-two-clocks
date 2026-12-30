"""F.5S cold-only canonical chunking and qualification (CPU-only rules)."""
from collections import Counter
from statistics import median
from time import perf_counter

from src.execution.phase_f_config import FROZEN
from src.execution.f5r_policy import (case_labels as prior_labels, FAMILIES, exact_trial,
    compare, metric_keys, valid_number)

CANONICAL='phase-f5s-canonical'
CANONICAL_LOGITS='phase-f5s-canonical-logits'
VARIANTS=(CANONICAL,CANONICAL_LOGITS)
HELDOUT_SEEDS=(10007,271828,104729)
CANONICAL_CHUNK_SIZE=128


def case_labels():
    return (*prior_labels(),*(f'{family}-seed{seed}' for seed in HELDOUT_SEEDS
                              for family in ('burst','pressure')))


def choose_chunk(offset,remaining,baseline_cap,canonical_cold):
    """Preserve absolute oracle boundaries, not just a relative 128 cap."""
    if offset<0 or remaining<=0 or baseline_cap<=0:
        raise ValueError('Invalid prefill state')
    if not canonical_cold:
        return min(baseline_cap,remaining)
    return min(baseline_cap,remaining,CANONICAL_CHUNK_SIZE-offset%CANONICAL_CHUNK_SIZE)


def canonical_prefill_ready(engine,r,emit):
    """One D43 prefill segment with a cold-only chunk override.

    Same trace/cooldown, one-segment FIFO, and publish-before-emit order
    as PhaseDEngine + SimplePhaseBEngine. No additional cache lookup.
    """
    started=perf_counter()
    engine._prefill_ran_this_step=True
    if engine._recheck_this_step: engine.recheck_prefill_same_step+=1
    if r.prefill_offset==0:
        matched=0
        if engine.prefix_cache is not None:
            blocks,matched=engine.prefix_cache.match(r.prompt_ids)
            if matched:
                engine.prefix_cache.restore_to_slot(engine.cache,r.kv_slot_id,blocks)
                r.prefill_offset=matched
        r.canonical_cold_prefill=(matched==0)
    # Request-owned flag survives every subsequent chunk. It never depends
    # on request IDs, arrival, output tokens or benchmark workload names.
    cap=engine.active_chunk if any(req.prefill_done for req in engine.active.values()) else engine.idle_chunk
    actual=choose_chunk(r.prefill_offset,r.remaining_prefill,cap,r.canonical_cold_prefill)
    engine.chunk_histogram[actual]=engine.chunk_histogram.get(actual,0)+1
    token=engine.executor.prefill_chunk(r,actual if r.canonical_cold_prefill else cap)
    if engine.prefix_cache is not None:
        engine.prefix_cache.insert_from_slot(engine.cache,r.kv_slot_id,r.prompt_ids,r.prefill_offset)
    if token is not None: engine.commit(r,token,emit)
    engine.step_trace.current.update(prefill_ran=True,prefill_ms=(perf_counter()-started)*1000)


def canonical_trace_checks(audit,requests,stats):
    """Validate actual chunk continuity, restoration and final LM-head accounting."""
    prompts={r['request_id']:len(r['prompt_ids']) for r in requests}
    hits=Counter()
    for event in audit.get('prefix_restores',[]): hits[event['request_id']]+=event['tokens']
    offsets={rid:h for rid,h in hits.items()}; finals=Counter(); hist=Counter(); valid=True
    for event in audit.get('prefills',[]):
        rid=event['request_id']; old=event['old']; q=event['chunk']; cap=event['cap']
        if rid not in prompts or not 0<=old<prompts[rid] or cap<=0:
            valid=False; continue
        remaining=prompts[rid]-old
        valid &= old==offsets.get(rid,0) and q==choose_chunk(old,remaining,cap,hits[rid]==0)
        valid &= bool(event['final'])==(q==remaining)
        offsets[rid]=old+q; hist[q]+=1
        if event['final']: finals[rid]+=1
    checks=dict(chunk_continuity=bool(valid and offsets==prompts),
                single_final_per_request=finals==Counter({rid:1 for rid in prompts}),
                histogram_matches={int(k):v for k,v in stats.get('prefill_chunk_histogram',{}).items()}==dict(hist),
                prefix_hits_accounted_for=sum(hits.values())==stats.get('prefix_hit_tokens'),
                cold_backend_unchanged=not any(e.get('changed') for e in audit.get('prefills',[])))
    final_rows=sum(p['chunk'] for p in audit.get('prefills',[]) if p['final'])
    selective=stats.get('phase_f_options',{}).get('selective_logits')
    checks['final_logits_match_actual_chunks']=(type(selective) is bool and
        stats.get('final_prefill_logit_rows')==(len(prompts) if selective else final_rows) and
        stats.get('final_prefill_logits_avoided')==(final_rows-len(prompts) if selective else 0))
    return checks


def mismatch_details(errors,audit):
    """Do not infer a prefix hit from a request ID or prompt length."""
    hits=Counter(); chunks={}; donors={}
    for row in audit.get('prefix_restores',[]):
        rid=row['request_id']; hits[rid]+=row['tokens']; donors.setdefault(rid,set()).update(row['donors'])
    for row in audit.get('prefills',[]): chunks.setdefault(row['request_id'],[]).append(dict(old=row['old'],chunk=row['chunk']))
    return [dict(e,prefix_hit_tokens=hits[e['request_id']] if e['request_id'] in chunks else None,
                 prefix_donors=sorted(donors.get(e['request_id'],())),prefill_chunks=chunks.get(e['request_id'],[]))
            for e in errors if 'request_id' in e]


def numerical_summary(report):
    labels=case_labels(); groups=report.get('workloads',{}); refs=report.get('oracle_token_ids',{})
    complete=bool(report.get('variants')==list(VARIANTS) and set(groups)==set(refs)==set(labels)
        and all(refs[k] and set(groups[k])==set(VARIANTS) for k in labels)
        and report.get('pinned_canary_exact') and report.get('oracle_ties_exact'))
    failures={v:[] for v in VARIANTS}; divergence=[]
    for label in labels:
        group=groups.get(label,{})
        for v in VARIANTS:
            row=group.get(v,{})
            if not exact_trial(row,refs.get(label)) or not row.get('audit',{}).get('complete') or not row.get('canonical_checks') or not all(row['canonical_checks'].values()):
                failures[v].append(label)
        a=group.get(CANONICAL,{}).get('result',{}).get('token_ids')
        b=group.get(CANONICAL_LOGITS,{}).get('result',{}).get('token_ids')
        if a is None or b is None or a!=b: divergence.append(label)
    exact={v:bool(complete and not failures[v]) for v in VARIANTS}
    eligible=bool(all(exact.values()) and not divergence)
    decision=('benchmark-canonical-logits' if eligible else 'blocked-incomplete' if not complete else
              'blocked-canonical-inexact' if not exact[CANONICAL] else 'blocked-selective-logits')
    return dict(complete=complete,exact=exact,failed_workloads=failures,
                selective_logits_divergent_workloads=divergence,selective_logits_identical=complete and not divergence,
                benchmark_variants=list(VARIANTS) if eligible else [],decision=decision,auto_promoted=False)


def reference_order(index):
    # Do not insert the historical replay between the paired candidates.
    # Balance historical before/after and both AB/BA orders over four rounds.
    pair=list(VARIANTS if index%2==0 else reversed(VARIANTS))
    return [FROZEN,*pair] if index%4<2 else [*pair,FROZEN]


def reference_comparisons(groups,count):
    """Historical D43 is descriptive only, never the numerical comparator."""
    result=[]
    for family in FAMILIES:
        base=groups.get(family,{}).get(FROZEN,[])
        for v in VARIANTS:
            rows=groups.get(family,{}).get(v,[])
            for key in (*metric_keys(family),'peak_allocated_mib'):
                if len(base)!=count or len(rows)!=count: continue
                pairs=[((a.get('metrics') or {}).get(key),(b.get('metrics') or {}).get(key)) for a,b in zip(base,rows)]
                if not all(valid_number(a) and valid_number(b) for a,b in pairs): continue
                old=median(a for a,b in pairs); new=median(b for a,b in pairs)
                delta=median(b-a for a,b in pairs)
                result.append(dict(workload=family,variant=v,metric=key,historical_median=old,candidate_median=new,
                    paired_delta=delta,paired_delta_percent=100*delta/max(old,.001),
                    historical_exact_trials=sum(bool(r.get('exact') and not r.get('errors')) for r in base)))
            counts=[(a.get('stats',{}).get('prefill_calls'),b.get('stats',{}).get('prefill_calls')) for a,b in zip(base,rows)]
            if len(counts)==count and all(valid_number(a) and valid_number(b) for a,b in counts):
                old=median(a for a,b in counts); new=median(b for a,b in counts); delta=median(b-a for a,b in counts)
                result.append(dict(workload=family,variant=v,metric='prefill_calls',historical_median=old,candidate_median=new,
                    paired_delta=delta,paired_delta_percent=100*delta/max(old,.001),
                    historical_exact_trials=sum(bool(r.get('exact') and not r.get('errors')) for r in base)))
    return result


def benchmark_summary(report,numerical,refs):
    groups=report.get('workloads',{}); count=report.get('settings',{}).get('trials',0); cal=report.get('calibration',{})
    complete=bool(numerical.get('benchmark_variants')==list(VARIANTS) and count>=8 and count%4==0 and
        set(groups)==set(FAMILIES) and all(set(groups[f])=={*VARIANTS,FROZEN} and
        all(len(groups[f][v])==count for v in (*VARIANTS,FROZEN)) for f in FAMILIES) and
        all(report.get('orders',{}).get(f)==[reference_order(i) for i in range(count)] for f in FAMILIES))
    if not complete or not cal.get('passed'):
        return dict(complete=False,decision='repeat-noisy-calibration' if not cal.get('passed') else 'blocked-incomplete',
                    recommended_variant=None,auto_promoted=False)
    failures={v:[f for f in FAMILIES if not all(exact_trial(r,refs[f]) for r in groups[f][v])] for v in (*VARIANTS,FROZEN)}
    screen=compare(groups,cal,CANONICAL,CANONICAL_LOGITS,trial_count=count)
    # Selective logits must not add rechecks. Unlike the historical cold
    # qualification this is an incremental safety condition for the new arm.
    recheck_ok=all(r['passed'] for r in screen['comparisons'] if r['metric'] in ('q1_recheck_calls','q1_recheck_rows'))
    screen['recheck_noninflation']=recheck_ok; screen['eligible']=bool(screen['eligible'] and recheck_ok and
        not failures[CANONICAL] and not failures[CANONICAL_LOGITS])
    selected=None if failures[CANONICAL] else CANONICAL_LOGITS if screen['eligible'] else CANONICAL
    return dict(complete=True,screen=screen,reference_only=reference_comparisons(groups,count),
        timed_failed_workloads=failures,recommended_variant=selected,auto_promoted=False,
        decision='blocked-timed-canonical-inexact' if selected is None else 'review-qualified-canonical-logits' if selected==CANONICAL_LOGITS else 'retain-canonical-reference')
