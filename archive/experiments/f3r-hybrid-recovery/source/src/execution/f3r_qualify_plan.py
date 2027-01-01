"""CPU-only F.3R.6 qualification policy and offline evidence checks."""
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median

from src.execution.f3r_tie_plan import paired_gain, valid_arm

BLOCK = 16
STRESS_SEEDS = (8128, 314159, 65537)
MINE_LIMIT = .03125
METRICS = ('full_ms', 'prompt_ms', 'worst_gap_ms')
AA_IDS = ('anchor-007', 'heldout-7', 'anchor-001', 'grid-021', 'prefix-hit-029')
ARMS = ('separate-raw', 'separate-positive', 'adaptive-raw', 'adaptive-positive')


@dataclass(frozen=True)
class AlignedDecision:
    mode: str
    chunk: int
    normal_steps: int
    capped_steps: int
    reason: str


def aligned_dispatch(batch, remaining, old_length, requested=256):
    """Do not add prefill iterations; only intermediate hybrid is block aligned.

    A final chunk may be irregular. An already unaligned legacy snapshot
    cannot publish an aligned intermediate hybrid boundary; fall back.
    """
    if not 0 <= batch <= 7 or remaining < 1 or old_length < 0 or not 1 <= requested <= 256:
        raise ValueError('Invalid dispatch shape')
    normal = ceil(remaining / requested)
    cap = min(requested, 256 - batch)
    width = cap // BLOCK * BLOCK
    capped = 1 + ceil(max(0, remaining - cap) / width) if width else normal + 1
    if not batch:
        return AlignedDecision('prefill', min(requested, remaining), normal, capped, 'no-decode')
    if remaining <= cap:
        return AlignedDecision('hybrid', remaining, normal, 1, 'final')
    reason = ('unaligned-prefix' if old_length % BLOCK else 'no-aligned-budget' if not width
              else 'extra-iteration' if capped > normal else 'aligned-intermediate')
    if reason == 'aligned-intermediate':
        return AlignedDecision('hybrid', width, normal, capped, reason)
    return AlignedDecision('separate', min(requested, remaining), normal, capped, reason)


def finite_margin(m):
    return isinstance(m, (int, float)) and isfinite(m) and m >= 0


def high_id_winner(row):
    return (finite_margin(row['margin']) and 0 < row['margin'] <= MINE_LIMIT
            and len(row['top2_ids']) == 2 and row['token'] == max(row['top2_ids']))


def margin_audit(trace):
    """Compare only pristine-matching committed prefixes, before any repair."""
    counts = dict(exposed_rows=0, excluded_prefix=0, fast_zero_rows=0, zero_flips=0,
                  positive_to_zero=0, positive_to_zero_flips=0, zero_to_positive=0,
                  zero_to_positive_flips=0, high_id_tiny_oracle=0, high_id_collapses=0,
                  high_id_to_lower_zero_flips=0,
                  nonfinite=0)
    zero_keys, flip_keys, targets, interesting = set(), set(), set(), []
    for e in trace:
        if not e['exposed']:
            continue
        if not e['comparable_prefix']:
            counts['excluded_prefix'] += 1
            continue
        counts['exposed_rows'] += 1
        s, f = e['oracle']['margin'], e['fast']['margin']
        if not finite_margin(s) or not finite_margin(f):
            counts['nonfinite'] += 1
            interesting.append(e)
            continue
        key = (e['request_id'], e['offset'])
        flip = not e['fast_matches_oracle']
        high = high_id_winner(e['oracle'])
        if s <= MINE_LIMIT: targets.add(key)
        counts['high_id_tiny_oracle'] += int(high)
        if f == 0:
            zero_keys.add(key)
            counts['fast_zero_rows'] += 1
            counts['zero_flips'] += int(flip)
            if flip: flip_keys.add(key)
            if s > 0:
                counts['positive_to_zero'] += 1
                counts['positive_to_zero_flips'] += int(flip)
                counts['high_id_collapses'] += int(high)
                counts['high_id_to_lower_zero_flips'] += int(high and flip
                    and set(e['oracle']['top2_ids'])==set(e['fast']['top2_ids'])
                    and e['fast']['token']==min(e['oracle']['top2_ids']))
        elif s == 0:
            counts['zero_to_positive'] += 1
            counts['zero_to_positive_flips'] += int(flip)
        if min(s, f) <= MINE_LIMIT or flip: interesting.append(e)
    return dict(**counts, distinct_zero=len(zero_keys), distinct_zero_flips=len(flip_keys),
                zero_keys=sorted(zero_keys), zero_flip_keys=sorted(flip_keys),
                exposed_mined_keys=sorted(targets), events=interesting)


def p95(values):
    """Nearest rank, conservative for the five predeclared calibration cases."""
    return sorted(values)[ceil(.95 * len(values)) - 1] if values else None


def equivalent(a, b):
    """Numerically and structurally equivalent paths, not elapsed-time equality."""
    fields = ('repairs', 'changed', 'checked_rows', 'zero_skipped', 'positive_tight_rows',
              'checkpoint_builds', 'reference_hits', 'prefix_violations')
    return (a.get('steps') == b.get('steps') and a.get('outputs') == b.get('outputs')
            and all(a.get('stats', {}).get(k) == b.get('stats', {}).get(k) for k in fields))


def calibrate(cases):
    """Lock tolerance before qualification: paired medians, 5 ms floor, 1.5% cap.

    Report individual trial absolute p95 as well. A noisy calibration fails
    rather than expanding the allowed regression after seeing the sweep.
    """
    complete = len(cases) == len(AA_IDS) and {c['case_id'] for c in cases} == set(AA_IDS) and all(c.get('complete',True) for c in cases)
    metrics = {}; exact = complete; stable = complete
    for c in cases:
        a, b = (c['arms'][k] for k in ('separate-positive-A', 'separate-positive-B'))
        exact &= valid_arm(a) and valid_arm(b) and equivalent(a, b)
    for m in METRICS:
        ratios, trial_diffs, med_diffs = [], [], []
        for c in cases:
            a, b = (c['arms'][k] for k in ('separate-positive-A', 'separate-positive-B'))
            gain = paired_gain(a, b, m)
            x, y = (v.get('timing', {}).get('samples', []) for v in (a, b))
            if gain is None or len(x) != 7 or len(y) != 7:
                stable = False; continue
            baseline = median((u[m]+v[m])/2 for u,v in zip(x,y,strict=True))
            med_diffs.append(abs(gain))
            trial_diffs.extend(abs(u[m]-v[m]) for u,v in zip(x,y,strict=True))
            ratios.append(abs(gain)/max(baseline, 1e-9) if abs(gain)>5. else 0.)
        ratio = p95(ratios)
        stable &= ratio is not None and ratio <= .015
        metrics[m] = dict(p95_trial_abs_ms=p95(trial_diffs), p95_case_abs_ms=p95(med_diffs),
                          empirical_ratio=ratio, locked_ratio=min(.015, ratio) if ratio is not None else 0.)
    return dict(complete=complete, exact=bool(exact), stable=bool(stable), passed=bool(exact and stable),
                metrics=metrics, floor_ms=5., maximum_ratio=.015)


def compare_case(c, calibration):
    a=c['arms']['adaptive-positive']; fallback=not a['hybrid_steps']
    gains={}; bands={}; violations=[]
    for control in ('separate-raw','separate-positive'):
        b=c['arms'][control];gains[control]={};bands[control]={}
        for m in METRICS:
            gain=paired_gain(a,b,m)
            base=b.get('timing',{}).get('samples',[])
            band=(max(5.,calibration['metrics'][m]['locked_ratio']*median(x[m] for x in base))
                  if fallback and base else 0.)
            gains[control][m]=gain;bands[control][m]=band
            if gain is None or gain < -band: violations.append(f'{control}:{m}')
    # Ignore annotations added to a step, but not actual dispatch.
    return dict(case_id=c['case_id'],hybrid=not fallback,gains=gains,bands=bands,violations=violations,
                fallback_equivalent=not fallback or equivalent(a,c['arms']['separate-positive']))


def stress_plans(rows, traces, seed):
    """All mined eligible prompts, no token/prompt mutation and no outcome filtering."""
    pool=[r for r in rows if r['output_tokens']>=4]; plans=[]; targets=[]
    for pre in rows:
        rid=pre['request_id']
        matches=[dict(offset=i,**row) for i,row in enumerate(traces[rid])
                 if finite_margin(row['margin']) and row['margin']<=MINE_LIMIT]
        if not matches: continue
        old=(len(pre['prompt_ids'])-1)//128*128
        b=1+len(plans)%7
        choices=[r['request_id'] for r in pool if r['request_id']!=rid]
        if len(choices)<b: raise ValueError('Insufficient held-out decode cohort')
        start=(len(plans)*5)%len(choices); ids=(choices[start:]+choices[:start])[:b]
        plans.append(dict(case_id=f'tie-{seed}-{len(plans)+1:02d}',context='tie-rich',seed=seed,
                          index=len(plans),request_id=rid,decode_ids=ids,batch=b,old_length=old,
                          remaining=len(pre['prompt_ids'])-old,requested=256,history=0,
                          noncontiguous=bool(len(plans)%2),donor_id=None))
        targets.extend(dict(request_id=rid,**x) for x in matches)
    return plans, targets
