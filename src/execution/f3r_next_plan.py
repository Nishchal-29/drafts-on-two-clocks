"""Pure helpers for F.3R targeted guard and packed-row boundary experiments."""
import math
from src.execution.f3r_plan import POLICIES, threshold

ONE_SHOT = ('raw', 'downstream-015625', *POLICIES[1:])
PERSISTENT = ('persistent-015625', 'persistent-0625', 'persistent-125')
LIMITS = {'015625': .015625, '0625': .0625, '125': .125}
REQUESTED_ROWS = (248, 255, 256, 257, 260, 264, 288)
REGRESSION_IDS = ('drift-05','drift-12')


def guard_limit(policy):
    if policy == 'downstream-015625': return .015625
    if policy in PERSISTENT: return LIMITS[policy.split('-')[-1]]
    return threshold(policy)


def persistent_policy(policy):
    return policy in PERSISTENT


def control_policy(policy):
    return 'downstream-125' if policy.startswith('stage-a') else policy


def bounded_chunk(batch, remaining, requested=256, cap=256):
    if not 1 <= batch <= 7 or not 1 <= requested <= 256 or remaining < 1 or cap <= batch:
        raise ValueError('Invalid mixed token budget')
    return min(requested, remaining, cap-batch)


def boundary_grid(batch):
    if not 1 <= batch <= 7: raise ValueError(batch)
    # Preserve the original C=256 arm even when its packed size was not requested.
    rows = sorted(set(REQUESTED_ROWS) | {batch+256})
    return [dict(batch=batch,packed_rows=m,chunk=m-batch,valid=1<=m-batch<=256) for m in rows]


def arm_exact(arm):
    return bool(arm.get('exact') and arm.get('finite') and arm.get('invariants') and not arm.get('unresolved'))


def regression_summary(cases, policies):
    results={}
    complete=(len(cases)==len(REGRESSION_IDS) and {c.get('case_id') for c in cases}==set(REGRESSION_IDS)
              and all(c.get('complete') for c in cases))
    for policy in policies:
        arms=[(c.get('controls',{}).get(control_policy(policy),{}),c.get('policies',{}).get(policy,{})) for c in cases]
        exact=bool(complete and all(arm_exact(x) and arm_exact(y) for x,y in arms))
        stats=[a.get('stats',{}) for pair in arms for a in pair]
        repairs=sum(s.get('repairs',0) for s in stats); checked=sum(s.get('checked_rows',0) for s in stats)
        repair_ms=sum(s.get('repair_ms',0.) for s in stats)
        results[policy]=dict(exact=exact, repairs=repairs, checked_rows=checked,
                             repair_rate=repairs/checked if checked else None,
                             repair_ms=repair_ms,mean_repair_ms=repair_ms/repairs if repairs else None,
                             stage_a_ms=sum(s.get('stage_a_ms',0.) for s in stats))
    return dict(complete=complete,policies=results,passing=[k for k,v in results.items() if v['exact']])


def paired_gain(samples, base, candidate, key='wall_ms'):
    from statistics import median
    a,b=samples[base],samples[candidate]
    if not a or len(a)!=len(b): raise ValueError('Paired samples required')
    return median(x[key]-y[key] for x,y in zip(a,b,strict=True))


def boundary_screen(micro_rows, completion_rows, exact_rows, passing_regression_policies=(), min_gain=15.):
    """Pilot evidence per batch. Never a scheduler allowlist or full gate."""
    out=[]
    for b in range(1,8):
        base=next((r for r in micro_rows if r['batch']==b and r['packed_rows']==b+256),None)
        cap=next((r for r in micro_rows if r['batch']==b and r['packed_rows']==256),None)
        completions=[r for r in completion_rows if r['batch']==b]
        exact=[r for r in exact_rows if r['batch']==b]
        saved=(paired_gain({'base':base['samples']['hybrid'],'cap':cap['samples']['hybrid']},'base','cap')
               if base and cap else None)
        # Require matched target prompt completion data for both final and long-prompt contexts.
        no_completion_regression=(len(completions)==2 and all(r['cap_gain_vs_uncapped_ms']>=0 and
                                                               r['cap_gain_vs_separate_ms']>=0 for r in completions))
        policies=sorted({p for r in exact for p,v in r.get('policies',{}).items() if v.get('exact')}
                        & set(passing_regression_policies))
        passing=[p for p in policies if len(exact)==2 and all(r.get('policies',{}).get(p,{}).get('exact') for r in exact)]
        gain=cap.get('paired_gain_ms') if cap else None
        out.append(dict(batch=b,packed_cap=256,chunk=256-b,raw_step_saving_ms=saved,
                        raw_gain_vs_separate_ms=gain,no_completion_regression=no_completion_regression,
                        exact_policies=passing,pilot_candidate=bool(base and cap and cap.get('agrees') and
                            cap.get('invariants') and isinstance(gain,(int,float)) and math.isfinite(gain) and
                            gain>=min_gain and saved>0 and no_completion_regression and passing)))
    return out
