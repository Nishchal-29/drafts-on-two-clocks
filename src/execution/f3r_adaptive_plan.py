"""Dependency-free dispatch, bounded reference ownership and evidence gates.

Experimental only: no request IDs, workload labels or oracle tokens enter dispatch.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median


REMAINING = (128, 249, 252, 255, 256, 257, 512, 640, 768, 1024)
THRESHOLDS = (.015625, .0625)
RECOVERY = ('cold', 'retain', 'checkpoint')
RAW_MODES = ('separate', 'uncapped', 'capped', '128', 'adaptive', 'lookahead')


@dataclass(frozen=True)
class Decision:
    mode: str
    chunk: int
    normal_steps: int
    capped_steps: int


def dispatch(batch, remaining, mode='adaptive', requested=256):
    if not 0 <= batch <= 7 or remaining < 1 or not 1 <= requested <= 256:
        raise ValueError('Invalid dispatch shape')
    if mode not in RAW_MODES:
        raise ValueError(mode)
    if mode == '128':
        requested = min(128, requested)
    cap = min(requested, 256-batch)
    normal = ceil(remaining/requested)
    capped = ceil(remaining/cap)
    c = min(remaining, requested)
    if not batch:
        return Decision('prefill', c, normal, capped)
    if mode == 'separate':
        return Decision('separate', c, normal, capped)
    if mode in ('uncapped', '128'):
        return Decision('hybrid', c, normal, capped)
    # Conservative: all remaining steps could be capped at this B.
    # Lookahead: use a cap now if future normal-sized steps can finish
    # within the original budget, otherwise fall back to separate.
    can_cap = (mode == 'capped' or capped <= normal or
               (mode == 'lookahead' and 1+ceil(max(0, remaining-cap)/requested) <= normal))
    return Decision('hybrid', min(cap, remaining), normal, capped) if can_cap else Decision('separate', c, normal, capped)


class ReferenceBudget:
    """Reserve worst-case KV bytes for each retained request, not just current length.

    This bounds retained reference capacity; transient model workspace/dynamic
    cache allocations are separately measured by CUDA peak memory statistics.
    """
    def __init__(self, limit_bytes, bytes_per_token):
        if limit_bytes < 0 or bytes_per_token <= 0:
            raise ValueError('Invalid reference budget')
        self.limit = limit_bytes
        self.bytes_per_token = bytes_per_token
        self.reserved = {}
        self.peak = 0

    def reserve(self, slot, prompt_length, output_budget):
        if slot<0 or prompt_length<1 or output_budget<1:
            raise ValueError('Invalid reference request')
        needed = (prompt_length + output_budget - 1)*self.bytes_per_token
        if slot in self.reserved:
            if self.reserved[slot] != needed:
                raise ValueError('Slot reused without releasing its reference')
            return True
        if sum(self.reserved.values()) + needed > self.limit:
            return False
        self.reserved[slot] = needed
        self.peak = max(self.peak, sum(self.reserved.values()))
        return True

    def release(self, slot):
        self.reserved.pop(slot, None)


def arm_name(mode, threshold=None, recovery=None):
    if threshold is None:
        return mode+'-raw'
    if threshold not in THRESHOLDS or recovery not in RECOVERY:
        raise ValueError('Unsupported guard')
    return f'{mode}-{threshold:g}-{recovery}'


def validation_plans(public, extra, capacity, suite='pilot'):
    """Matched, diverse real prompt trajectories plus historical boundary anchors.

    The pinned graph reserves its final position. Never truncate prompts or
    extend the graph to manufacture coverage of infeasible lengths.
    """
    if suite not in ('pilot','full'):
        raise ValueError(suite)
    from src.execution.hybrid_plan import common_prefix
    rows=[r for group in public.values() for r in group]
    all_rows=rows+[r for group in extra.values() for r in group]
    if len({r['request_id'] for r in all_rows})!=len(all_rows):
        raise ValueError('Duplicate request IDs')
    valid=[r for r in all_rows if len(r['prompt_ids'])+r['output_tokens']-1<=capacity-1]
    if len(valid)<8:
        raise ValueError('Insufficient valid requests')
    plans=[];skipped=[]
    def pick_decode(b,pre,index,pool,minimum=4):
        choices=[r for r in pool if r['request_id']!=pre['request_id'] and r['output_tokens']>=minimum]
        if len(choices)<b:raise ValueError('Insufficient decode rows')
        off=(index*5)%len(choices)
        return [r['request_id'] for r in (choices[off:]+choices[:off])[:b]]
    def add(pre,b,remaining,index,kind,*,donor=None,nc=False,requested=256,decode_ids=None,history=1):
        old=len(pre['prompt_ids'])-remaining
        assert old>=0
        plans.append(dict(case_id=f'{kind}-{len(plans)+1:03d}',context=kind,index=index,
            request_id=pre['request_id'],batch=b,remaining=remaining,old_length=old,
            requested=requested,decode_ids=decode_ids if decode_ids is not None else pick_decode(b,pre,index,valid),
            history=history,noncontiguous=nc,donor_id=donor))
    # Reuse exactly the old public boundary states, separately from the
    # diverse grid (same selection order/history as F.3R Next).
    p0=next((r for r in valid if r['request_id']=='p0'),None)
    if p0 is not None and len(p0['prompt_ids'])>=640:
        for b in range(1,8):
            for remaining in (256,640):
                add(p0,b,remaining,2,'anchor',nc=remaining==640,
                    decode_ids=pick_decode(b,p0,2,rows))
    for i,r in enumerate(REMAINING):
        choices=[p for p in valid if len(p['prompt_ids'])>=r]
        if not choices:
            skipped.append(dict(remaining=r,reason='no unmodified prompt fits pinned KV capacity'))
            continue
        batches=range(1,8) if suite=='full' else (i%7+1,)
        for b in batches:
            index=i*7+b
            # Rotate candidate prompts, preferring public and seeded fixtures
            # equally where their lengths permit.
            pre=choices[index%len(choices)]
            add(pre,b,r,index,'grid',nc=bool(index%2))
    # Eight consecutive mixed steps cannot occur with the 256-token cap in
    # this fixed capacity. A smaller requested budget exercises that lifecycle
    # without pretending to evaluate a production 1024-token shape.
    long=[r for r in valid if len(r['prompt_ids'])>=512]
    for b in (range(1,8) if suite=='full' else (3,7)):
        if not long:break
        pre=long[b%len(long)]
        add(pre,b,512,b+10,'consecutive-64',requested=64,nc=bool(b%2),
            decode_ids=pick_decode(b,pre,b+10,rows,minimum=12))
    # Genuine shared-prefix donor, compared with identical no-donor context.
    found=[]
    for pre in sorted(valid,key=lambda r:(r not in rows,-len(r['prompt_ids']))):
        donors=[(min(common_prefix(pre['prompt_ids'],donor['prompt_ids']),len(pre['prompt_ids'])-1),donor)
                for donor in valid if pre is not donor]
        n,donor=max(donors,key=lambda x:x[0])
        # Prefer a canonical reference-aligned prefix, while retaining short
        # block-aligned hits when that is all the fixture actually shares.
        old=n//128*128 if n>=128 else n//16*16
        if old>=16:
            found.append((pre,donor,old))
        if len(found)>=7:break
    for index,(pre,donor,old) in enumerate(found[:7 if suite=='full' else 2]):
        b=index+1;remaining=len(pre['prompt_ids'])-old
        ids=pick_decode(b,pre,index,valid)
        for source in (None,donor['request_id']):
            add(pre,b,remaining,index,'prefix-hit' if source else 'prefix-miss',donor=source,nc=True,decode_ids=ids)
    return plans,skipped


def exact(arm):
    return bool(arm.get('exact') and arm.get('finite') and arm.get('invariants')
                and not arm.get('unresolved'))


def select_recovery(cases, thresholds=THRESHOLDS):
    """Select fastest *passing* recovery per threshold, using both historical cases.

    Selection is a pilot only. Expanded validation is mandatory and no raw
    result or missing record can qualify a recovery.
    """
    out = {}
    complete=(len(cases)==2 and {c.get('case_id') for c in cases}=={'drift-05','drift-12'}
              and all(c.get('complete') for c in cases))
    for threshold in thresholds:
        choices = {}
        for recovery in RECOVERY:
            key = arm_name('hybrid', threshold, recovery)
            control = arm_name('separate', threshold, recovery)
            arms = [c.get('arms', {}).get(k, {}) for c in cases for k in (key, control)]
            if complete and all(exact(a) and a.get('trials_exact') and a.get('timing') for a in arms):
                times = [a['timing']['median_full_ms'] for a in arms]
                if all(isfinite(t) and t > 0 for t in times):
                    choices[recovery] = sum(times)
        out[str(threshold)] = dict(scores_ms=choices, selected=min(choices, key=choices.get) if choices else None)
    return out


def screen(cases, expected_ids, candidates, *, full_suite, min_gain_ms=15., tolerance_ms=0.):
    """Strict exactness and actual matched wall-clock gain, never authorization."""
    complete = bool(expected_ids and len(cases)==len(expected_ids)
                    and {c['case_id'] for c in cases}==set(expected_ids)
                    and all(c.get('complete') for c in cases))
    results = {}
    for candidate, control in candidates.items():
        pairs = [(c.get('arms',{}).get(candidate,{}), c.get('arms',{}).get(control,{})) for c in cases]
        ok = complete and all(exact(a) and exact(b) and a.get('trials_exact') and b.get('trials_exact')
                              for a,b in pairs)
        gains=[]; completion=[]; gaps=[]; raw_gains=[]; hybrid_gains=[]; raw_completion=[]; active_gaps=[]
        for c,(a,b) in zip(cases,pairs):
            raw = c.get('arms',{}).get('separate-raw',{})
            uncapped = c.get('arms',{}).get(candidate.replace('adaptive-', 'uncapped-',1).replace('lookahead-', 'uncapped-',1),{})
            if not all('timing' in x for x in (a,b,raw,uncapped)):
                continue
            x,y,z,u=(v['timing'] for v in (a,b,raw,uncapped))
            def paired(lhs,rhs,k):
                aa,bb=lhs['samples'],rhs['samples']
                if not aa or len(aa)!=len(bb):
                    raise ValueError('Missing paired trials')
                return median(p[k]-q[k] for p,q in zip(aa,bb,strict=True))
            gains.append(paired(y,x,'full_ms'))
            raw_gains.append(paired(z,x,'full_ms'))
            hybrid_gains.append(paired(u,x,'prompt_ms'))
            completion.append(paired(y,x,'prompt_ms'))
            raw_completion.append(paired(z,x,'prompt_ms'))
            gaps.append(paired(y,x,'worst_gap_ms'))
            active_gaps.append(paired(z,x,'worst_gap_ms'))
        all_timed=bool(pairs and len(gains)==len(pairs) and
                       all(isfinite(v) for seq in (gains,completion,gaps,raw_gains,raw_completion,active_gaps,hybrid_gains) for v in seq))
        # Require no regression relative to the real raw baseline AND matching
        # guarded separate. Uncapped is reported, not a required comparator:
        # conservative fallback intentionally trades some raw speed for safety.
        latency_ok=all_timed and min(completion+raw_completion+gaps+active_gaps+gains+raw_gains)>=-tolerance_ms
        hybrid_used=any(a.get('hybrid_steps',0)>0 for a,b in pairs)
        results[candidate]=dict(exact=bool(ok),all_timed=all_timed,hybrid_used=hybrid_used,
            median_full_gain_ms=median(gains) if gains else None,
            median_gain_vs_raw_ms=median(raw_gains) if raw_gains else None,
            worst_prompt_gain_ms=min(raw_completion) if raw_completion else None,
            worst_gap_gain_ms=min(active_gaps) if active_gaps else None,
            median_prompt_gain_vs_uncapped_ms=median(hybrid_gains) if hybrid_gains else None,
            no_regression=bool(latency_ok),
            pilot_pass=bool(ok and latency_ok and hybrid_used and median(raw_gains)>=min_gain_ms),
            expanded_pass=bool(full_suite and ok and latency_ok and hybrid_used and median(raw_gains)>=min_gain_ms))
    return dict(complete=complete,policies=results,scheduler_authorized=False,
                ready_for_scheduler_pilot=bool(full_suite and any(v['expanded_pass'] for v in results.values())))
