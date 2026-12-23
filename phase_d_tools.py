"""Phase D.1/D.2 T4 correctness gates and reproducible benchmark runner.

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

CONTROL = 'phase-c-graph'
VERIFY = 'phase-d-verify'
LOCAL = 'phase-d-ngram-local'
GLOBAL = 'phase-d-ngram'
VARIANTS = ('v0', 'v2', CONTROL, VERIFY, LOCAL, GLOBAL)
GATE_VARIANTS = (CONTROL, VERIFY, LOCAL, GLOBAL)
BENCH_VARIANTS = (CONTROL, LOCAL, GLOBAL)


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
    if not name.startswith('phase-d-'):
        return []
    errors = []
    checks = {
        'speculative_batches_match_verify_calls': stats['speculative_batches'] == stats['verify_calls'],
        'q1_fallback_uses_graph': stats['q1_fallback_batches'] == stats['graph_decode_calls'],
        'one_fast_target_forward_per_decode_round': stats['decode_calls'] == stats['verify_calls'] + stats['graph_decode_calls'],
        'serial_target_calls_accounted_for': stats.get('serial_target_calls', 0) == sum(stats.get(key, 0) for key in ('serial_prefill_calls', 'serial_catchup_calls', 'serial_decode_calls')),
        'serial_changes_accounted_for': stats.get('serial_changed_groups', 0) <= stats.get('serial_recheck_rows', 0),
        'all_proposals_accounted_for': stats['proposed_before_gate'] == stats['verify_proposed_tokens'] + stats['gated_drafts'],
        'no_unverified_commit': stats['verify_accepted_tokens'] <= stats['verify_proposed_tokens'],
        'all_temporary_positions_accounted_for': stats['verify_input_tokens'] == stats['verify_committed_tokens'] + stats['verify_rolled_back_positions'],
        'not_empty_verifier_diagnostic': name != VERIFY or stats['verify_calls'] > 0,
    }
    if name in (LOCAL, GLOBAL):
        checks['only_committed_outputs_indexed'] = stats['ngram_observed_output_tokens'] == sum(map(len, token_ids.values()))
        checks['local_indexes_released'] = stats['ngram_active_local_indexes'] == 0
        checks['local_only_has_empty_global_index'] = name != LOCAL or stats['ngram_global_entries'] == 0
    for check, ok in checks.items():
        if not ok:
            errors.append({'telemetry_invariant': check})
    return errors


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
                  'serial_prefill_calls', 'serial_catchup_calls', 'serial_decode_calls', 'total_target_forwards')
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
                vals = [s[key] for s in internal if key in s]
                if vals:
                    print(' ', key, round(statistics.median(vals), 4))
            if any(group['errors']):
                print('  errors:', [errors for errors in group['errors'] if errors][:2])
            if group['exceptions']:
                print('  exceptions:', group['exceptions'])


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
    from tests.oracle import oracle_generate

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Select one Colab T4'
    assert torch.cuda.get_device_name(0).endswith('T4')
    assert torch.cuda.get_device_capability(0) == (7, 5)
    assert str(torch.__version__) == '2.12.0+cu126'
    assert transformers.__version__ == '5.15.1'
    ctx = load_context()
    assert next(ctx.target.parameters()).dtype == torch.float16

    inputs = json.loads(Path('public-inputs.json').read_text(encoding='utf-8'))
    settings = {'command': args.command, 'trials': args.trials, 'variants': args.variants,
                'seed': args.seed, 'max_draft': args.max_draft,
                'min_batch_drafts': args.min_batch_drafts, 'verification': 'eager-padded',
                'q1_fallback': 'cuda-graph', 'logit_margin': args.logit_margin,
                'numeric_guard': 'reference-shaped serial target for low-margin decisions'}
    report = {'environment': {'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
                             'transformers': transformers.__version__, 'target_revision': TARGET_REVISION},
              'settings': settings, 'workloads': {}}

    def clear():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # outside timed replay only

    def factory(name, c):
        if name == 'v0':
            return BaselineEngine(c)
        if name == 'v2':
            return make_v2(c)
        if name == CONTROL:
            return make_simple(c, CONTROL)
        return make_phase_d(c, name, max_draft=args.max_draft, min_batch_drafts=args.min_batch_drafts,
                            logit_margin=args.logit_margin)

    cases = []
    if args.command == 'gate':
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
    if args.command in ('gate', 'bench'):
        cases.extend((family, family, inputs[family], None) for family in ('burst', 'pressure'))
    if args.command in ('gate', 'stress'):
        for seed in args.seed:
            case = fixtures(inputs, ctx.target.config.vocab_size, seed)
            cases.extend((f'{family}-seed{seed}', family, case[family], None) for family in ('burst', 'pressure'))

    failed = False
    for label, family, requests, expected in cases:
        print(f'\n=== {label.upper()} ({len(requests)} requests) ===', flush=True)
        if expected is None:
            print('Generating independent greedy references...', flush=True)
            expected = {r['request_id']: oracle_generate(ctx, r['prompt_ids'], r['output_tokens']) for r in requests}
        groups = {name: {'trials': [], 'metrics': [], 'internal_stats': [], 'errors': [], 'exceptions': []}
                  for name in args.variants}
        report['workloads'][label] = groups
        names = list(args.variants if family == 'burst' else reversed(args.variants))
        for i in range(args.trials):
            shift = i % len(names)
            for name in names[shift:] + names[:shift]:
                clear()
                latest = {}
                group = groups[name]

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
                    errors.extend(telemetry_errors(name, stats, result['token_ids']))
                    m = calculate_metrics(result, requests)
                    m['exact_request_fraction'] = sum(result['token_ids'].get(rid) == ref for rid, ref in expected.items()) / len(expected)
                    group['trials'].append(result)
                    group['metrics'].append(m)
                    group['internal_stats'].append(stats)
                    group['errors'].append(errors)
                    print(json.dumps(m), flush=True)
                    if name.startswith('phase-d-'):
                        keys = ('decode_calls', 'graph_decode_calls', 'verify_calls', 'verify_q_histogram',
                                'verify_proposed_tokens', 'verify_accepted_tokens', 'draft_acceptance_rate',
                                'serial_recheck_rows', 'serial_changed_groups', 'serial_target_calls',
                                'decode_tokens_per_target_forward')
                        print('  Phase D:', json.dumps({k: stats[k] for k in keys}), flush=True)
                        if stats.get('serial_corrections'):
                            print('  Rechecked corrections:', json.dumps(stats['serial_corrections']), flush=True)
                    if errors:
                        failed = True
                        print('FIRST ERROR:', errors[0], flush=True)
                except Exception as exc:
                    failed = True
                    group['exceptions'].append({'trial': i+1, 'error': repr(exc)})
                    print('REPLAY FAILED:', repr(exc), flush=True)
                    traceback.print_exc()
                finally:
                    latest.clear()
                    save(args.out, report)
                if failed and (args.command == 'gate' or args.fail_fast):
                    raise SystemExit(f'Correctness/runtime gate failed; partial results saved to {args.out}.')
    summarize(args.out)
    if failed:
        raise SystemExit('At least one replay failed. Do not promote a failed variant.')
    if args.command == 'gate':
        print('\nALL PHASE D EXACTNESS GATES PASSED.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('gate', 'bench', 'stress', 'summary'))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS)
    parser.add_argument('--trials', type=int)
    parser.add_argument('--seed', nargs='+', type=int, default=[729, 1931])
    parser.add_argument('--max-draft', type=int, default=4)
    parser.add_argument('--min-batch-drafts', type=int, default=2)
    parser.add_argument('--logit-margin', type=float, default=0.25,
                        help='Recheck committed predictions with FP16 top-two logit gap at or below this value')
    parser.add_argument('--out')
    parser.add_argument('--fail-fast', action='store_true')
    args = parser.parse_args()
    args.out = args.out or f'results/phase_d_{args.command if args.command != "summary" else "bench"}.json'
    if args.command == 'summary':
        summarize(args.out)
        return
    args.variants = args.variants or list(GATE_VARIANTS if args.command == 'gate' else BENCH_VARIANTS)
    args.trials = args.trials if args.trials is not None else (1 if args.command == 'gate' else 3)
    if (args.trials < 1 or len(set(args.variants)) != len(args.variants) or
            len(set(args.seed)) != len(args.seed) or not 1 <= args.max_draft <= 4 or args.min_batch_drafts < 1 or
            not math.isfinite(args.logit_margin) or args.logit_margin < 0):
        parser.error('Positive trial/gate counts, unique variants/seeds and 1 <= max-draft <= 4 required')
    execute(args)


if __name__ == '__main__':
    main()
