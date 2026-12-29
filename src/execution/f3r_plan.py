"""Dependency-free planning/gating for the experimental F.3R probe."""
import math

BATCHES = tuple(range(1, 8))
CHUNKS = (32, 64, 128, 256)
THRESHOLDS = (.0625, .125)
POLICIES = ('raw', 'downstream-0625', 'downstream-125', 'stage-a-downstream-125')


def threshold(policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    return None if policy == 'raw' else (.0625 if policy == 'downstream-0625' else .125)


def needs_repair(tainted, margin, limit):
    return bool(tainted and limit is not None and (not math.isfinite(margin) or margin <= limit))


def shape_grid():
    return [(b, c, final) for b in BATCHES for c in CHUNKS for final in (False, True)]


def empirical_cost(stats, margin_batch_ms):
    """Amortized measured costs, not a guarantee about a particular mixed step."""
    checked = stats.get('checked_rows', 0)
    repairs = stats.get('repairs', 0)
    repaired_ms = stats.get('repair_ms', 0.)
    batches = stats.get('checked_batches', 0)
    mixed = stats.get('mixed_steps', 0)
    rate = repairs / checked if checked else None
    mean_repair = repaired_ms / repairs if repairs else None
    # Account for full validation continuation, not a lucky single shape.
    per_mixed = ((batches * margin_batch_ms + repaired_ms + stats.get('stage_a_ms', 0.)) / mixed
                 if mixed else None)
    return dict(checked_rows=checked, repair_rate=rate, mean_repair_ms=mean_repair,
                checked_batches=batches, mixed_steps=mixed, overhead_per_mixed_ms=per_mixed)


def gate(report, min_gain=15.):
    cases = report.get('cases', [])
    rows = report.get('shape_rows', [])
    expected = set(shape_grid())
    complete = (report.get('complete') is True and report.get('canary_exact') is True
                and bool(cases) and len(cases) == len(report.get('case_ids', []))
                and {c['case_id'] for c in cases} == set(report['case_ids'])
                and all(c.get('complete') for c in cases)
                and len(rows) == len(expected) and {tuple(r['shape']) for r in rows} == expected)
    out = {}
    for policy in POLICIES:
        # A policy must also repair partition-sensitive control states, if any.
        records = [c.get('policies', {}).get(policy, {}) for c in cases]
        exact = bool(complete and all(r.get('exact') and r.get('control_exact') and
                                     r.get('finite') and r.get('invariants') and not r.get('unresolved')
                                     for r in records))
        coverage = {tuple(s) for r in records for s in r.get('shapes', [])}
        consecutive = any(r.get('max_consecutive', 0) >= 2 for r in records)
        timing = report.get('empirical', {}).get(policy, {}).get('overhead_per_mixed_ms')
        candidates = []
        for r in rows:
            gain = r.get('paired_gain_ms')
            if (exact and consecutive and tuple(r['shape']) in coverage and r.get('agrees') and
                    r.get('matched_states') and isinstance(gain, (int, float)) and math.isfinite(gain) and
                    isinstance(timing, (int, float)) and math.isfinite(timing) and gain-timing >= min_gain):
                candidates.append(dict(shape=r['shape'], raw_gain_ms=gain, estimated_net_gain_ms=gain-timing))
        out[policy] = dict(exact=exact, covered_shapes=len(coverage), consecutive=consecutive,
                           eligible=candidates)
    return dict(complete=complete, policies=out, proceed_to_scheduler=any(p['eligible'] for p in out.values()))
