"""Phase D.1/D.2/D.2.1/D.3/D.4/D.4.3 T4 correctness gates and benchmark runner.

Reuses the exact stress fixtures from tools.py (seeds 729 and 1931), the
existing replay driver, metrics, and independent 128-token-prefill oracle.
No oracle output ever enters a timed engine or proposer.
"""
import argparse
import gc
import json
import math
import statistics
import traceback
from pathlib import Path

from tools import fixtures, mismatches, save
from src.speculative.policy import (D4_VARIANTS, D4_PLUS_VARIANTS, D4_PLUS_GATED_VARIANTS,
                                    D4_GRAPH_MIN_BATCH, D43_VARIANTS, D43_LATENCY,
                                    D43_TEMPORAL_MODES, D43_EARLY_GATE_REASONS,
                                    DEFAULT_LATENCY_BUDGET_MS, INITIAL_VERIFY_MS,
                                    INITIAL_RECHECK_MS, LATENCY_EMA_ALPHA)

CONTROL = 'phase-c-graph'
VERIFY = 'phase-d-verify'
LOCAL = 'phase-d-ngram-local'
GLOBAL = 'phase-d-ngram'
FIXED = 'phase-d21-fixed'
GRAPH = 'phase-d3-graph'
# Variant names are not a reliable prefix test: phase-d21-fixed and
# phase-d3-graph are Phase D engines too. Use the same explicit registry
# for config construction, result eligibility, telemetry and logging.
PHASE_D_VARIANTS = (VERIFY, LOCAL, GLOBAL, FIXED, GRAPH, *D4_PLUS_VARIANTS)
GRAPH_VARIANTS = (GRAPH, *D4_GRAPH_MIN_BATCH)
VARIANTS = ('v0', 'v2', CONTROL, *PHASE_D_VARIANTS)
GATE_VARIANTS = (CONTROL, VERIFY, LOCAL, GLOBAL)
BENCH_VARIANTS = (CONTROL, LOCAL, GLOBAL)
GUARD_SCOPES = ('all', 'verify', 'verify-history', 'off')
GUARD_FALLBACKS = ('serial', 'q1-serial')
SWEEP_MARGINS = (0., 0.015625, 0.03125, 0.0625, 0.125)


def experiment_configs(args):
    """Explicit labels keep old D.1/D.2 runs and D.2.1 ablations distinct."""
    configs = {}
    for name in args.variants:
        if name not in PHASE_D_VARIANTS:
            configs[name] = {'variant': name}
            continue
        if args.command != 'sweep':
            configs[name] = dict(variant=name, guard_scope=args.guard_scope,
                                 guard_fallback=args.guard_fallback, logit_margin=args.logit_margin)
            if name == GRAPH:
                configs[name]['graph_min_batch'] = args.graph_min_batch
            elif name in D4_PLUS_VARIANTS:
                gated = name in D4_PLUS_GATED_VARIANTS
                configs[name].update(
                    prefill_aware=gated, early_emit=True, defer_recheck_prefill=False,
                    defer_readmitted_recheck_prefill=True,
                    min_draft_coverage=getattr(args, 'min_draft_coverage', 0.35) if gated else 0.0,
                    graph_min_batch=D4_GRAPH_MIN_BATCH.get(name), trace_steps=True)
                if name in D43_VARIANTS:
                    configs[name].update(temporal_mode=D43_TEMPORAL_MODES[name],
                                         skip_proposals_on_early_gate=True,
                                         latency_budget_ms=getattr(args, 'latency_budget_ms', DEFAULT_LATENCY_BUDGET_MS) if name == D43_LATENCY else None)
                    if name == D43_LATENCY:
                        configs[name].update(initial_verify_ms=INITIAL_VERIFY_MS,
                                             initial_recheck_ms=INITIAL_RECHECK_MS,
                                             latency_ema_alpha=LATENCY_EMA_ALPHA)
            continue
        for scope in args.scopes:
            for margin in args.margins:
                for fallback in args.fallbacks:
                    if margin == 0 or scope == 'off':
                        label = f'{name}|off'
                        config = dict(variant=name, guard_scope='off', guard_fallback='serial', logit_margin=0.)
                    else:
                        label = f'{name}|{scope}|{fallback}|m={margin:g}'
                        config = dict(variant=name, guard_scope=scope, guard_fallback=fallback, logit_margin=margin)
                    configs[label] = config
    return configs


def group_exact(group, trials):
    return (len(group['metrics']) == trials and len(group['errors']) == trials
            and not any(group['errors']) and not group['exceptions']
            and all(m['exact_request_fraction'] == 1.0 for m in group['metrics']))


def sweep_candidates(data):
    """A partial result or failed replay cannot appear as an exact candidate."""
    workloads = data['workloads']
    required = data['settings']['case_labels']
    trials = data['settings']['trials']
    control_exact = all(CONTROL in workloads.get(w, {}) and group_exact(workloads[w][CONTROL], trials)
                        for w in required)
    rows = []
    for label, cfg in data['settings']['experiments'].items():
        if cfg['variant'] not in PHASE_D_VARIANTS:
            continue
        exact = [w for w in required if label in workloads.get(w, {}) and group_exact(workloads[w][label], trials)]
        rows.append({'candidate': label, **cfg, 'exact_cases': len(exact), 'required_cases': len(required),
                     'all_exact': control_exact and len(exact) == len(required),
                     'failed_or_missing_cases': [w for w in required if w not in exact]})
    return rows


class CommitGuard:
    """Check the driver contract per step without providing any future data."""
    def __init__(self, engine):
        self.engine = engine

    def step(self, arrivals, emit):
        counts = {}

        def checked(rid, token):
            counts[rid] = counts.get(rid, 0) + 1
            assert counts[rid] <= 8, f'More than eight commits for {rid} in one step'
            assert type(token) is int
            emit(rid, token)

        self.engine.step(arrivals, checked)


def telemetry_errors(name, stats, token_ids):
    if name not in PHASE_D_VARIANTS:
        return []
    errors = []
    checks = {
        'speculative_batches_match_verify_calls': stats['speculative_batches'] == stats['verify_calls'],
        'q1_fallback_uses_graph': stats['q1_fallback_batches'] == stats['graph_decode_calls'],
        'one_fast_target_forward_per_decode_round': stats['decode_calls'] == stats['verify_calls'] + stats['graph_decode_calls'],
        'serial_target_calls_accounted_for': stats.get('serial_target_calls', 0) == sum(stats.get(key, 0) for key in ('serial_prefill_calls', 'serial_catchup_calls', 'serial_decode_calls')),
        'serial_changes_accounted_for': stats.get('serial_changed_groups', 0) <= stats.get('serial_recheck_rows', 0),
        'q1_rechecked_rows_accounted_for': stats.get('q1_recheck_rows', 0) == stats.get('q1_recheck_resolved_rows', 0) + stats.get('q1_recheck_escalated_rows', 0),
        'q1_rechecks_at_most_once_per_verify': stats.get('q1_recheck_calls', 0) <= stats['verify_calls'],
        'q1_escalations_counted_as_serial': stats.get('q1_recheck_escalated_rows', 0) <= stats.get('serial_recheck_rows', 0),
        'serial_policy_has_no_q1_recheck': stats.get('guard_fallback') != 'serial' or stats.get('q1_recheck_calls', 0) == 0,
        'all_proposals_accounted_for': stats['proposed_before_gate'] == stats['verify_proposed_tokens'] + stats['gated_drafts'],
        'no_unverified_commit': stats['verify_accepted_tokens'] <= stats['verify_proposed_tokens'],
        'all_temporary_positions_accounted_for': stats['verify_input_tokens'] == stats['verify_committed_tokens'] + stats['verify_rolled_back_positions'],
        'not_empty_verifier_diagnostic': name != VERIFY or stats['verify_calls'] > 0,
    }
    if 'total_target_forwards' in stats:
        checks['all_target_calls_accounted_for'] = stats['total_target_forwards'] == (
            stats['prefill_calls'] + stats['decode_calls'] + stats.get('q1_recheck_calls', 0) + stats['serial_target_calls'])
    scope = stats.get('guard_scope', 'all')
    checked = stats.get('guard_checked_rows', {})
    serial_sources = stats.get('serial_guard_sources', {})
    if scope in ('verify', 'verify-history', 'off'):
        checks['no_ordinary_prefill_guard'] = checked.get('prefill', 0) == 0
    if scope in ('verify', 'off'):
        checks['no_ordinary_q1_guard'] = checked.get('graph-q1', 0) == checked.get('eager-q1', 0) == 0
    if scope == 'off' or stats.get('logit_margin', 1) is None:
        checks['disabled_guard_zero_extra_calls'] = stats.get('serial_target_calls', 0) == stats.get('q1_recheck_calls', 0) == 0
    if serial_sources:
        checks['serial_sources_accounted_for'] = sum(serial_sources.values()) == stats.get('serial_recheck_rows', 0)
    if name in (LOCAL, GLOBAL, FIXED, GRAPH, *D4_PLUS_VARIANTS):
        checks['only_committed_outputs_indexed'] = stats['ngram_observed_output_tokens'] == sum(map(len, token_ids.values()))
        checks['local_indexes_released'] = stats['ngram_active_local_indexes'] == 0
        checks['local_only_has_empty_global_index'] = name == GLOBAL or stats['ngram_global_entries'] == 0
    if 'graph_verify_calls' in stats:
        checks['graph_eager_verify_calls_accounted_for'] = stats['verify_calls'] == stats['graph_verify_calls'] + stats['eager_verify_calls']
        checks['fixed_graph_physical_tokens'] = stats['graph_verify_physical_tokens'] == 40 * stats['graph_verify_calls']
        checks['only_graph_variants_use_verify_graph'] = name in GRAPH_VARIANTS or stats['graph_verify_calls'] == 0
        checks['deferrals_only_on_recheck_steps'] = stats.get('prefill_deferred_steps', 0) <= stats.get('recheck_steps', 0)
        checks['early_emits_are_verified'] = stats['early_emit_tokens'] <= stats['verify_committed_tokens']
    if name in D4_PLUS_VARIANTS:
        reasons = stats['gate_reason_counts']
        gated = name in D4_PLUS_GATED_VARIANTS
        checks['gate_accounts_for_decode_rounds'] = sum(reasons.values()) == stats['decode_calls']
        checks['gate_accounts_for_speculation'] = reasons.get('speculate', 0) == stats['verify_calls']
        checks['gate_accounts_for_q1_fallback'] = sum(v for k,v in reasons.items() if k != 'speculate') == stats['q1_fallback_batches']
        checks['gate_draft_tokens_accounted_for'] = stats['prefill_gated_drafts'] + stats['coverage_gated_drafts'] <= stats['gated_drafts']
        checks['d4_early_emit_enabled'] = stats['early_emit'] and not stats['defer_recheck_prefill']
        checks['only_readmitted_prefill_deferred'] = stats['prefill_deferred_steps'] == stats['readmit_recheck_deferred_steps']
        checks['no_forced_prefills_in_d4'] = stats['prefill_forced_after_defer'] == 0
        checks['correct_prefill_gate_policy'] = stats['prefill_aware'] == gated
        if gated:
            checks['no_speculation_with_active_prefill'] = stats['speculative_with_active_prefill_batches'] == 0
            checks['no_speculative_recheck_prefill_collision'] = stats['recheck_prefill_same_step'] == 0
        else:
            checks['cleanup_has_no_new_gate'] = reasons.get('active_prefill', 0) == reasons.get('low_coverage', 0) == 0
        histogram = stats['graph_verify_batch_histogram']
        checks['graph_batch_histogram_accounted_for'] = sum(histogram.values()) == stats['graph_verify_calls']
        threshold = D4_GRAPH_MIN_BATCH.get(name)
        checks['d4_graph_threshold_configured'] = stats['graph_min_batch'] == threshold
        checks['graph_dispatch_respects_threshold'] = not histogram if threshold is None else all(int(b) >= threshold for b in histogram)
        checks['has_step_trace'] = isinstance(stats['worst_step_trace'], dict)
        if name in D43_VARIANTS:
            checks['d43_temporal_mode_configured'] = stats['temporal_mode'] == D43_TEMPORAL_MODES[name]
            checks['d43_early_gates_skip_proposals'] = stats['proposal_skipped_batches'] == sum(reasons.get(k, 0) for k in D43_EARLY_GATE_REASONS)
            checks['d43_all_proposal_batches_accounted_for'] = stats['proposal_lookup_batches'] + stats['proposal_skipped_batches'] == stats['decode_calls']
            checks['d43_no_invented_prefill_drafts'] = stats['prefill_gated_drafts'] == 0
            checks['d43_cooldown_blocks_prefill_transition'] = stats['speculative_after_prefill_batches'] == 0
            checks['d43_no_draft_batch_was_evaluated'] = stats['no_draft_batches'] == reasons.get('no_drafts', 0)
            checks['d43_lookup_calls_only_for_evaluated_rows'] = stats['ngram_lookup_calls'] <= stats['proposal_lookup_rows']
            checks['d43_finished_emit_state_released'] = stats['last_emit_tracked_rows'] == 0
            if 'decode_batch_histogram' in stats:
                checks['d43_all_proposal_rows_accounted_for'] = stats['proposal_lookup_rows'] + stats['proposal_skipped_rows'] == sum(int(b)*n for b,n in stats['decode_batch_histogram'].items())
            if name == D43_LATENCY:
                checks['d43_latency_budget_respected_at_gate'] = stats['latency_gate_max_allowed_gap_ms'] <= stats['latency_budget_ms']
                checks['d43_budget_rejections_exceed_budget'] = (stats['latency_gate_max_blocked_gap_ms'] > stats['latency_budget_ms']) if reasons.get('latency_budget', 0) else stats['latency_gate_max_blocked_gap_ms'] == 0
                checks['d43_latency_checks_accounted_for'] = stats['latency_gate_checks'] == stats['proposal_lookup_batches'] + reasons.get('latency_budget', 0)
                checks['d43_verify_samples_accounted_for'] = stats['latency_verify_samples'] == stats['verify_calls']
                checks['d43_stage_a_samples_accounted_for'] = stats['latency_recheck_samples'] == stats['q1_recheck_calls']
                checks['d43_estimates_at_least_initial_floor'] = stats['estimated_verify_ms'] >= INITIAL_VERIFY_MS and stats['estimated_recheck_ms'] >= INITIAL_RECHECK_MS
            else:
                checks['d43_cooldown_has_no_latency_gate'] = stats['latency_gate_checks'] == reasons.get('latency_budget', 0) == 0
    for check, ok in checks.items():
        if not ok:
            errors.append({'telemetry_invariant': check})
    return errors


def driver_worst_steady_gap_trace(result, requests, stats):
    """Join driver-measured gaps to diagnostic engine-side boundary step spans.

    Cohort labels belong exclusively to benchmark analysis after replay.
    A slowest step and a worst inter-token gap are not the same metric.
    """
    best = None
    for req in requests:
        if not req.get('steady', False):
            continue
        rid = req['request_id']
        times = result['commit_ms'][rid]
        for i, (a, b) in enumerate(zip(times, times[1:]), 1):
            gap = b - a
            if best is None or gap > best['driver_gap_ms']:
                best = dict(request_id=rid, token_index=i, previous_token_index=i-1,
                            driver_gap_ms=gap, previous_commit_ms=a, commit_ms=b)
    if best is None:
        return None
    trace = stats.get('worst_gap_trace_by_request', {}).get(best['request_id'])
    # Host and driver timers are sampled at slightly different instants.
    # Don't claim boundary attribution when the winning token pair differs.
    best['trace_matches_driver_token_pair'] = bool(trace and trace['token_index'] == best['token_index'])
    if best['trace_matches_driver_token_pair']:
        best['trace'] = trace
    return best


def summarize(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    metric_keys = ('p95_ttft_ms', 'p95_worst_gap_ms', 'makespan_ms',
                   'output_tokens_per_second', 'peak_allocated_mib')
    stats_keys = ('decode_calls', 'decode_tokens_per_target_forward', 'graph_decode_calls',
                  'verify_calls', 'verify_proposed_tokens', 'verify_accepted_tokens',
                  'draft_acceptance_rate', 'verify_padding_tokens', 'verify_rolled_back_positions',
                  'q1_fallback_batches', 'below_min_batches', 'ngram_local_hits', 'ngram_global_hits',
                  'proposal_wall_ms', 'verification_wall_ms', 'fallback_wall_ms', 'ngram_index_ms',
                  'serial_recheck_rows', 'serial_changed_groups', 'serial_target_calls',
                  'serial_prefill_calls', 'serial_catchup_calls', 'serial_decode_calls', 'total_target_forwards',
                  'q1_recheck_calls', 'q1_recheck_rows', 'q1_recheck_resolved_rows', 'q1_recheck_escalated_rows',
                   'q1_recheck_changed_first', 'q1_recheck_wall_ms', 'serial_recheck_wall_ms',
                  'graph_verify_calls', 'eager_verify_calls', 'graph_verify_wall_ms', 'eager_verify_wall_ms',
                  'graph_verify_physical_tokens', 'graph_verify_inactive_tokens', 'early_emit_groups',
                  'early_emit_tokens', 'recheck_steps', 'prefill_deferred_steps', 'prefill_forced_after_defer',
                  'prefill_gated_drafts', 'coverage_gated_drafts', 'speculative_with_active_prefill_batches',
                  'speculative_while_waiting_batches', 'readmit_recheck_deferred_steps',
                  'recheck_prefill_same_step', 'proposal_lookup_batches', 'proposal_lookup_rows',
                  'proposal_skipped_batches', 'proposal_skipped_rows', 'latency_gate_checks',
                  'latency_gate_max_allowed_gap_ms', 'latency_gate_max_blocked_gap_ms',
                  'speculative_after_prefill_batches', 'estimated_verify_ms', 'estimated_recheck_ms',
                  'latency_verify_samples', 'latency_recheck_samples')
    if 'pinned_oracle' in data:
        print('PINNED CANARY:', data['pinned_oracle'])
    for family, groups in data['workloads'].items():
        print('\n' + family.upper())
        ref = groups.get(CONTROL, {}).get('metrics', [])
        primary = 'p95_worst_gap_ms' if family.startswith('pressure') else 'p95_ttft_ms'
        for name, group in groups.items():
            ms = group['metrics']
            internal = group['internal_stats']
            exact = (len(ms) == data['settings']['trials'] and
                     len(group['errors']) == len(ms) and not any(group['errors']) and
                     not group['exceptions'] and all(m['exact_request_fraction'] == 1.0 for m in ms))
            row = {'all_exact': exact, 'trials': len(ms)}
            for key in metric_keys:
                vals = [m[key] for m in ms if m.get(key) is not None]
                if vals:
                    row[key] = round(statistics.median(vals), 3)
            if ref and ms and all(m.get(primary) is not None for m in ref + ms):
                row['primary_speedup_vs_phase_c_graph'] = round(
                    statistics.median(m[primary] for m in ref) /
                    max(0.001, statistics.median(m[primary] for m in ms)), 3)
            print(name, json.dumps(row))
            for key in stats_keys:
                vals = [s[key] for s in internal if s.get(key) is not None]
                if vals:
                    print(' ', key, round(statistics.median(vals), 4))
            if any(group['errors']):
                print('  errors:', [errors for errors in group['errors'] if errors][:2])
            if group['exceptions']:
                print('  exceptions:', group['exceptions'])
    if data['settings']['command'] == 'sweep':
        print('\nSWEEP EXACTNESS (all tested cases; not a production guarantee)')
        for row in sweep_candidates(data):
            print(json.dumps(row))


def execute(args):
    import torch
    import transformers
    from metrics import calculate_metrics
    from practice import run_replay
    from src.baseline import BaselineEngine
    from src.model import load_context, TARGET, TARGET_REVISION
    from src.phase_b_and_c import make_simple
    from src.phase_d import make_phase_d
    from src.static_engine import make_v2
    from src.cuda_graph_decoder import clear_shared_graph_runtimes
    from tests.oracle import oracle_generate

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Select one Colab T4'
    assert torch.cuda.get_device_name(0).endswith('T4')
    assert torch.cuda.get_device_capability(0) == (7, 5)
    assert str(torch.__version__) == '2.12.0+cu126'
    assert transformers.__version__ == '5.15.1'
    ctx = load_context()
    assert next(ctx.target.parameters()).dtype == torch.float16

    inputs = json.loads(Path('public-inputs.json').read_text(encoding='utf-8'))
    experiments = experiment_configs(args)
    settings = {'command': args.command, 'trials': args.trials, 'variants': args.variants, 'experiments': experiments,
                'seed': args.seed, 'max_draft': args.max_draft,
                'min_batch_drafts': args.min_batch_drafts, 'verification': 'fixed-q5-graph-or-eager' if any(v in GRAPH_VARIANTS for v in args.variants) else 'eager-padded', 'graph_min_batch': args.graph_min_batch,
                'min_draft_coverage': args.min_draft_coverage,
                'latency_budget_ms': args.latency_budget_ms,
                'q1_fallback': 'cuda-graph', 'logit_margin': args.logit_margin,
                'guard_scope': args.guard_scope, 'guard_fallback': args.guard_fallback,
                'scopes': args.scopes, 'fallbacks': args.fallbacks, 'margins': args.margins,
                'public_only': args.public_only,
                'numeric_guard': 'configurable scoped serial or Q1-then-serial recheck'}
    report = {'environment': {'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
                             'transformers': transformers.__version__, 'target_revision': TARGET_REVISION},
              'settings': settings, 'workloads': {}}

    last_profile = None
    mixed_graph_profiles = any(v in GRAPH_VARIANTS for v in args.variants)

    def clear(name):
        nonlocal last_profile
        # No replay engine is alive here. Reuse equal graph profiles while
        # releasing incompatible pools before measuring another variant.
        variant = experiments[name]['variant']
        profile = 'q1+q5-848' if variant in GRAPH_VARIANTS else (
            'q1-840' if variant.startswith('phase-') else 'no-graph')
        if mixed_graph_profiles and profile != last_profile:
            clear_shared_graph_runtimes(ctx.target)
        last_profile = profile
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # outside timed replay only

    def factory(name, c):
        cfg = experiments[name]
        name = cfg['variant']
        if name == 'v0':
            return BaselineEngine(c)
        if name == 'v2':
            return make_v2(c)
        if name == CONTROL:
            return make_simple(c, CONTROL)
        return make_phase_d(c, name, max_draft=args.max_draft, min_batch_drafts=args.min_batch_drafts,
                            logit_margin=cfg['logit_margin'], guard_scope=cfg['guard_scope'],
                            guard_fallback=cfg['guard_fallback'],
                            graph_min_batch=cfg.get('graph_min_batch', args.graph_min_batch),
                            min_draft_coverage=cfg.get('min_draft_coverage', args.min_draft_coverage),
                            latency_budget_ms=cfg.get('latency_budget_ms') or args.latency_budget_ms)

    cases = []
    if args.command in ('gate', 'sweep'):
        # Compare the reference itself to the organizer-published pinned canary
        # before trusting any generated expected output.
        canary = json.loads(Path('public-oracle.json').read_text(encoding='utf-8'))
        assert canary['target'] == TARGET and canary['revision'] == TARGET_REVISION
        assert canary['gpu'].endswith('T4') and canary['dtype'] == 'float16'
        assert canary['torch'] == str(torch.__version__) and canary['transformers'] == transformers.__version__
        request = canary['request']
        pinned = canary['expected_token_ids']
        reference = oracle_generate(ctx, request['prompt_ids'], request['output_tokens'])
        report['pinned_oracle'] = {'expected_token_ids': pinned, 'reference_token_ids': reference,
                                   'exact': reference == pinned}
        save(args.out, report)
        if reference != pinned:
            raise SystemExit('Independent oracle failed the pinned canary. Stop before benchmarking.')
        cases.append(('canary', 'burst', [request], {request['request_id']: pinned}))
    if args.command in ('gate', 'pilot', 'bench', 'sweep'):
        cases.extend((family, family, inputs[family], None) for family in ('burst', 'pressure'))
    if args.command in ('gate', 'pilot', 'stress', 'sweep') and not args.public_only:
        for seed in args.seed:
            case = fixtures(inputs, ctx.target.config.vocab_size, seed)
            cases.extend((f'{family}-seed{seed}', family, case[family], None) for family in ('burst', 'pressure'))

    settings['case_labels'] = [label for label, _, _, _ in cases]
    save(args.out, report)
    failed = False
    for label, family, requests, expected in cases:
        print(f'\n=== {label.upper()} ({len(requests)} requests) ===', flush=True)
        if expected is None:
            print('Generating independent greedy references...', flush=True)
            expected = {r['request_id']: oracle_generate(ctx, r['prompt_ids'], r['output_tokens']) for r in requests}
        groups = {name: {'trials': [], 'metrics': [], 'internal_stats': [], 'errors': [], 'exceptions': []}
                  for name in experiments}
        report['workloads'][label] = groups
        names = list(experiments if family == 'burst' or args.command == 'sweep' else reversed(experiments))
        for i in range(args.trials):
            shift = i % len(names)
            for name in names[shift:] + names[:shift]:
                clear(name)
                latest = {}
                group = groups[name]
                run_failed = False

                def tracked(c):
                    latest.clear()  # discard warmup engine before allocating fresh replay state
                    engine = factory(name, c)
                    latest['engine'] = engine
                    return CommitGuard(engine)

                print(f'{label} | {name} | trial {i+1}/{args.trials}', flush=True)
                try:
                    result = run_replay(factory=tracked, context=ctx, requests=requests, workload=family)
                    engine = latest.pop('engine')
                    stats = engine.get_stats() if hasattr(engine, 'get_stats') else {}
                    errors = mismatches(result['token_ids'], expected)
                    trace = getattr(getattr(engine, 'executor', None), 'decision_trace', {})
                    for error in errors:
                        pos = error.get('position_zero_based')
                        if pos is not None:
                            for decision in trace.get(error.get('request_id'), []):
                                if decision['offset'] <= pos < decision['offset'] + len(decision['committed']):
                                    error['decision'] = decision
                                    break
                    del engine, trace
                    errors.extend(telemetry_errors(experiments[name]['variant'], stats, result['token_ids']))
                    m = calculate_metrics(result, requests)
                    m['exact_request_fraction'] = sum(result['token_ids'].get(rid) == ref for rid, ref in expected.items()) / len(expected)
                    if family == 'pressure' and 'worst_step_trace' in stats:
                        stats['driver_worst_steady_gap_trace'] = driver_worst_steady_gap_trace(result, requests, stats)
                    group['trials'].append(result)
                    group['metrics'].append(m)
                    group['internal_stats'].append(stats)
                    group['errors'].append(errors)
                    print(json.dumps(m), flush=True)
                    if experiments[name]['variant'] in PHASE_D_VARIANTS:
                        keys = ('decode_calls', 'graph_decode_calls', 'verify_calls', 'verify_q_histogram',
                                'verify_proposed_tokens', 'verify_accepted_tokens', 'draft_acceptance_rate',
                                'serial_recheck_rows', 'serial_changed_groups', 'serial_target_calls',
                                'decode_tokens_per_target_forward', 'guard_checked_rows', 'serial_guard_sources',
                                'q1_recheck_calls', 'q1_recheck_rows', 'q1_recheck_resolved_rows', 'q1_recheck_escalated_rows',
                                 'q1_recheck_wall_ms', 'serial_recheck_wall_ms', 'total_target_forwards',
                                'graph_verify_calls', 'eager_verify_calls', 'graph_verify_wall_ms', 'eager_verify_wall_ms',
                                'early_emit_groups', 'early_emit_tokens', 'prefill_deferred_steps', 'prefill_forced_after_defer')
                        print('  Phase D:', json.dumps({k: stats[k] for k in keys}), flush=True)
                        if stats.get('serial_corrections'):
                            print('  Rechecked corrections:', json.dumps(stats['serial_corrections']), flush=True)
                        if experiments[name]['variant'] in D4_PLUS_VARIANTS:
                            keys = ('gate_reason_counts', 'prefill_gated_drafts', 'coverage_gated_drafts',
                                    'speculative_with_active_prefill_batches', 'speculative_while_waiting_batches',
                                    'readmit_recheck_deferred_steps', 'recheck_prefill_same_step',
                                    'graph_verify_batch_histogram', 'worst_step_trace')
                            print('  Phase D.4:', json.dumps({k: stats[k] for k in keys}), flush=True)
                            if experiments[name]['variant'] in D43_VARIANTS:
                                keys = ('temporal_mode', 'latency_budget_ms', 'proposal_skipped_batches',
                                        'proposal_skipped_rows', 'proposal_lookup_batches', 'proposal_lookup_rows',
                                        'latency_gate_checks', 'latency_gate_max_allowed_gap_ms',
                                        'latency_gate_max_blocked_gap_ms', 'speculative_after_prefill_batches',
                                        'estimated_verify_ms', 'estimated_recheck_ms',
                                        'latency_verify_samples', 'latency_recheck_samples')
                                print('  Phase D.4.3:', json.dumps({k: stats[k] for k in keys}), flush=True)
                            if stats.get('driver_worst_steady_gap_trace'):
                                print('  Worst steady gap:', json.dumps(stats['driver_worst_steady_gap_trace']), flush=True)
                    if errors:
                        run_failed = failed = True
                        print('FIRST ERROR:', errors[0], flush=True)
                except Exception as exc:
                    run_failed = failed = True
                    group['exceptions'].append({'trial': i+1, 'error': repr(exc)})
                    print('REPLAY FAILED:', repr(exc), flush=True)
                    traceback.print_exc()
                finally:
                    latest.clear()
                    save(args.out, report)
                if run_failed and (args.command == 'gate' or args.fail_fast or (args.command == 'sweep' and name == CONTROL)):
                    raise SystemExit(f'Correctness/runtime gate failed; partial results saved to {args.out}.')
    summarize(args.out)
    if args.command == 'sweep':
        print('\nSweep finished; failed candidates remain explicitly ineligible. Run a strict gate before benchmarking a selected candidate.')
        return
    if failed:
        raise SystemExit('At least one replay failed. Do not promote a failed variant.')
    if args.command == 'gate':
        print('\nALL PHASE D EXACTNESS GATES PASSED.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('gate', 'pilot', 'bench', 'stress', 'sweep', 'summary'))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS)
    parser.add_argument('--trials', type=int)
    parser.add_argument('--seed', nargs='+', type=int)
    parser.add_argument('--max-draft', type=int, default=4)
    parser.add_argument('--min-batch-drafts', type=int, default=2)
    parser.add_argument('--min-draft-coverage', type=float, default=0.35,
                        help='Required proposing-row fraction for D.4 gated variants only')
    parser.add_argument('--latency-budget-ms', type=float, default=DEFAULT_LATENCY_BUDGET_MS,
                        help='Predicted inter-token gap budget for phase-d43-latency-aware')
    parser.add_argument('--graph-min-batch', type=int, choices=range(1, 10), default=4)
    parser.add_argument('--logit-margin', type=float,
                        help='Positive top-two logit gap threshold; 0 disables the guard')
    parser.add_argument('--guard-scope', choices=GUARD_SCOPES)
    parser.add_argument('--guard-fallback', choices=GUARD_FALLBACKS)
    parser.add_argument('--scopes', nargs='+', choices=GUARD_SCOPES, default=['verify'])
    parser.add_argument('--fallbacks', nargs='+', choices=GUARD_FALLBACKS, default=['serial', 'q1-serial'])
    parser.add_argument('--margins', nargs='+', type=float, default=list(SWEEP_MARGINS))
    parser.add_argument('--public-only', action='store_true', help='Only canary and public traces (scope ablation sweep only)')
    parser.add_argument('--out')
    parser.add_argument('--fail-fast', action='store_true')
    args = parser.parse_args()
    args.out = args.out or f'results/phase_d_{args.command if args.command != "summary" else "bench"}.json'
    if args.command == 'summary':
        summarize(args.out)
        return
    args.variants = args.variants or list(
        GATE_VARIANTS if args.command == 'gate' else
        (CONTROL, LOCAL, *D4_VARIANTS) if args.command == 'pilot' else BENCH_VARIANTS)
    args.seed = args.seed if args.seed is not None else ([729, 2026] if args.command == 'pilot' else [729, 1931])
    d4_run = any(v in D4_PLUS_VARIANTS for v in args.variants)
    args.logit_margin = args.logit_margin if args.logit_margin is not None else (0.125 if d4_run else 0.25)
    args.guard_scope = args.guard_scope or ('verify' if d4_run else 'all')
    args.guard_fallback = args.guard_fallback or ('q1-serial' if d4_run else 'serial')
    args.trials = args.trials if args.trials is not None else (1 if args.command in ('gate', 'pilot', 'sweep') else 3)
    if (args.trials < 1 or len(set(args.variants)) != len(args.variants) or
            len(set(args.seed)) != len(args.seed) or not 1 <= args.max_draft <= 4 or args.min_batch_drafts < 1 or
            not math.isfinite(args.logit_margin) or args.logit_margin < 0 or
            not math.isfinite(args.min_draft_coverage) or not 0 <= args.min_draft_coverage <= 1 or
            not math.isfinite(args.latency_budget_ms) or args.latency_budget_ms <= 0 or
            any(not math.isfinite(m) or m < 0 for m in args.margins)):
        parser.error('Positive trial/gate counts, unique variants/seeds and 1 <= max-draft <= 4 required')
    if args.public_only and args.command != 'sweep':
        parser.error('--public-only is only for diagnostic sweeps, not strict gates')
    if args.command == 'sweep' and any(v in (FIXED, GRAPH, *D4_PLUS_VARIANTS) for v in args.variants):
        parser.error('Use gate/bench/stress for D.3/D.4 variants')
    if args.command == 'sweep' and CONTROL not in args.variants:
        parser.error('Include phase-c-graph in every sweep')
    execute(args)


if __name__ == '__main__':
    main()
