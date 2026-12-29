"""Dependency-free experiment registry and promotion rules."""
from dataclasses import dataclass
from statistics import median


CONTROL = 'phase-c-graph'
FROZEN = 'phase-d43-cooldown'
SEEDS = (729, 1931, 42, 2026)


@dataclass(frozen=True)
class Options:
    selective_logits: bool = False
    batched_prefix: bool = False
    emit_before_copy: bool = False
    fusion: str = 'none'


F1 = {
    'phase-f1-logits': Options(selective_logits=True),
    'phase-f1-prefix': Options(batched_prefix=True),
    'phase-f1-early-emit': Options(emit_before_copy=True),
    'phase-f1-combined': Options(True, True, True),
}
F2 = {
    'phase-f2-qkv': 'qkv',
    'phase-f2-gateup': 'gateup',
    'phase-f2-fused': 'both',
}
VARIANTS = (CONTROL, FROZEN, *F1, *F2)


def options(variant, base=FROZEN):
    if variant in F1:
        return F1[variant]
    if variant in F2:
        if base != FROZEN and base not in F1:
            raise ValueError("F.2 base must be frozen D.4.3 or an exact F.1 variant")
        selected = F1.get(base, Options())
        return Options(selected.selective_logits, selected.batched_prefix,
                       selected.emit_before_copy, F2[variant])
    if variant in (CONTROL, FROZEN):
        return Options()
    raise ValueError(f"Unknown Phase F variant: {variant}")


def case_labels(command, seeds=SEEDS):
    if command == 'gate':
        return ['canary', 'burst', 'pressure', *[f'{w}-seed{s}' for s in seeds for w in ('burst', 'pressure')]]
    if command == 'bench':
        return ['burst', 'pressure']
    if command == 'stress':
        return [f'{w}-seed{s}' for s in seeds for w in ('burst', 'pressure')]
    raise ValueError(command)


def group_exact(group, trials):
    return (len(group.get('trials', [])) == len(group.get('metrics', [])) ==
            len(group.get('internal_stats', [])) == len(group.get('errors', [])) == trials
            and not any(group['errors']) and not group.get('exceptions')
            and all(m.get('exact_request_fraction') == 1.0 for m in group['metrics']))


def exact_variants(report):
    settings = report['settings']
    result = []
    for v in settings['variants']:
        if 'workers' in report:
            worker = report['workers'].get(v, {})
            if worker.get('returncode') != 0:
                continue
            if v in F2:
                parity = worker.get('reference_parity', {})
                if set(parity) != set(settings['case_labels']) or any(parity.values()):
                    continue
        if all(group_exact(report['workloads'].get(w, {}).get(v, {}), settings['trials'])
               for w in settings['case_labels']):
            result.append(v)
    return result


def replay_screen(report, control, candidate, tolerance=.03, require_primary_win=True):
    """Use complete exact trials only. Tolerance covers ordinary timing noise.

    For public promotion require a primary clock improvement; for stress
    validation merely reject material regressions in either clock/makespan.
    """
    exact = exact_variants(report)
    if control not in exact or candidate not in exact:
        return dict(candidate=candidate, eligible=False, reason='incomplete or inexact')
    ratios, primary = [], []
    for label, groups in report['workloads'].items():
        if label == 'canary':
            continue
        key = 'p95_worst_gap_ms' if label.startswith('pressure') else 'p95_ttft_ms'
        keys = {key, 'p95_ttft_ms', 'makespan_ms'}
        for k in sorted(keys):
            a = median(m[k] for m in groups[control]['metrics'])
            b = median(m[k] for m in groups[candidate]['metrics'])
            ratio = b/max(.001, a)
            ratios.append(ratio)
            if k == key:
                primary.append(ratio)
    if not primary:
        return dict(candidate=candidate, eligible=False, reason='missing timed workloads')
    return dict(candidate=candidate, eligible=max(ratios) <= 1+tolerance and
                (not require_primary_win or min(primary) < 1),
                worst_ratio=max(ratios), mean_primary_ratio=sum(primary)/len(primary),
                tolerance=tolerance)


def fusion_screen(report, control, candidate, min_gain=0.03):
    """Matched-shape host-wall speedups, with a hard no-go on missing cases.

    Primary screen is the median relative gain across eager prefill and
    verify shapes. Q1 is independently checked for a material regression.
    Raw synthetic argmax differences are diagnostic, not a replacement for
    the strict replay gate.
    """
    key = lambda r: (r['operation'], r['batch'], r['context'], r['query'])
    def rows(v):
        return {key(r): r for r in report['rows'] if r['variant'] == v}
    a, b = rows(control), rows(candidate)
    if not report.get('complete') or not a or set(a) != set(b):
        return {'candidate': candidate, 'eligible': False, 'reason': 'missing/incomplete paired shapes'}
    gains = [(k, 1-b[k]['wall_ms']/a[k]['wall_ms']) for k in a if a[k]['wall_ms'] > 0]
    eager = [g for k,g in gains if k[0] in ('intermediate_prefill', 'final_prefill', 'eager_verify')]
    graph = [g for k,g in gains if k[0] == 'q1_graph']
    if not eager or not graph:
        return {'candidate': candidate, 'eligible': False, 'reason': 'missing required operation'}
    return dict(candidate=candidate, eligible=median(eager) >= min_gain and median(graph) >= -min_gain,
                eager_median_gain=median(eager), q1_median_gain=median(graph), minimum_gain=min_gain)
