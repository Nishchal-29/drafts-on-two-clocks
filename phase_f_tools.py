"""Isolated Phase F.1/F.2 replay gates. No writes to Phase E or D artifacts."""
import argparse
import gc
import json
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from dataclasses import asdict

from metrics import calculate_metrics
from phase_d_tools import telemetry_errors, driver_worst_steady_gap_trace
from phase_e_tools import (TrackedFactory, check_environment, validate_trial, compare_tokens,
                           read_json, write_json, sha256)
from tools import fixtures, mismatches
from src.execution.phase_f_config import (CONTROL, FROZEN, F1, F2, VARIANTS, SEEDS,
                                          options, case_labels, group_exact, exact_variants)


def load_pinned(args):
    import torch
    import transformers
    from src.model import load_context, TARGET, TARGET_REVISION
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability(0) == (7, 5)
    env = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
               transformers=transformers.__version__, target_revision=TARGET_REVISION)
    canary = read_json(args.canary)
    check_environment(env, canary)
    assert canary['target'] == TARGET and canary['dtype'] == 'float16'
    ctx = load_context()
    assert next(ctx.target.parameters()).dtype == torch.float16 and not ctx.target.training
    return ctx, env


def cases(args, vocab):
    inputs = read_json(args.inputs)
    suite = args.suite
    all_cases = {'canary': [read_json(args.canary)['request']], **inputs}
    if suite in ('gate', 'stress'):
        for seed in args.seed:
            for family, requests in fixtures(inputs, vocab, seed).items():
                all_cases[f'{family}-seed{seed}'] = requests
    return {w: all_cases[w] for w in case_labels(suite, args.seed)}


def fingerprints(args):
    return dict(inputs_sha256=sha256(args.inputs), canary_sha256=sha256(args.canary),
                suite=args.suite, seed=args.seed)


def oracle_worker(args):
    from tests.oracle import oracle_generate
    ctx, env = load_pinned(args)
    canary = read_json(args.canary)
    req = canary['request']
    compare_tokens({req['request_id']: oracle_generate(ctx, req['prompt_ids'], req['output_tokens'])},
                   {req['request_id']: canary['expected_token_ids']}, 'pristine pinned canary')
    result = dict(environment=env, fingerprints=fingerprints(args), pinned_canary_exact=True, oracle={})
    for label, requests in cases(args, ctx.target.config.vocab_size).items():
        print(f'Pristine independent oracle: {label}', flush=True)
        result['oracle'][label] = {r['request_id']: oracle_generate(ctx, r['prompt_ids'], r['output_tokens'])
                                    for r in requests}
    write_json(args.out, result)


def empty_group():
    return dict(trials=[], metrics=[], internal_stats=[], errors=[], exceptions=[])


def phase_f_errors(variant, opts, stats, token_ids):
    failures = telemetry_errors(FROZEN, stats, token_ids) if variant != CONTROL else []
    if variant == CONTROL:
        if stats['verify_calls'] or stats['decode_calls'] != stats['graph_decode_calls']:
            failures.append({'telemetry_invariant': 'phase_c_graph_only'})
    if variant in F1 or variant in F2:
        checks = {
            'phase_f_options': stats['phase_f_options'] == asdict(opts),
            'all_final_prefills': stats['final_prefill_calls'] == len(token_ids),
            'selective_logits_only_final': (stats['final_prefill_logit_rows'] == len(token_ids)
                                            if opts.selective_logits else stats['final_prefill_logits_avoided'] == 0),
            'immediate_final_prefills': stats['early_prefill_emits'] == (len(token_ids) if opts.emit_before_copy else 0),
            'prefix_copy_accounting': stats['prefix_copy_operations'] + stats['prefix_copy_operations_avoided'] ==
                                      2*stats['prefix_stored_blocks'],
            'prefix_copy_two_per_batch': stats['prefix_copy_operations'] == 2*stats['prefix_copy_batches'],
            'fused_reference_storage': stats['shared_projection_storage'] and stats['fusion_mode'] == opts.fusion,
            'fused_groups': stats['fused_groups'] == {'none': 0, 'qkv': 28, 'gateup': 28, 'both': 56}[opts.fusion],
        }
        failures += [{'telemetry_invariant': k} for k, ok in checks.items() if not ok]
    return failures


def worker(args):
    import torch
    from tests.oracle import oracle_generate
    from practice import run_replay
    from src.phase_f import make_phase_f
    from src.execution.fused_projections import prepare_fusion
    variant = args.variant
    ctx, env = load_pinned(args)
    ref = read_json(args.reference)
    assert ref['environment'] == env and ref['fingerprints'] == fingerprints(args)
    assert ref['pinned_canary_exact']
    suite = cases(args, ctx.target.config.vocab_size)
    assert set(suite) == set(ref['oracle'])
    opts = options(variant, args.base)
    report = dict(environment=env, variant=variant, options=asdict(opts), reference_parity={},
                  workloads={w: empty_group() for w in suite})
    write_json(args.out, report)
    failed = False
    try:
        if variant in F1 or variant in F2:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            runtime = prepare_fusion(ctx.target, opts.fusion)
            gc.collect()
            torch.cuda.synchronize()
            report['weight_storage'] = {**runtime.stats(), 'allocated_before_mib': before/2**20,
                'allocated_after_mib': torch.cuda.memory_allocated()/2**20,
                'steady_allocated_delta_mib': (torch.cuda.memory_allocated()-before)/2**20,
                'repack_peak_mib': torch.cuda.max_memory_allocated()/2**20}
            print('Weight storage:', json.dumps(report['weight_storage']), flush=True)
            # Independently compare unfused views with the pristine oracle
            # before capturing a fused graph. These tokens are never passed
            # to the engine; all reference work is outside timed replays.
            if opts.fusion != 'none':
                with runtime.unfused():
                    req = read_json(args.canary)['request']
                    compare_tokens({req['request_id']: oracle_generate(ctx, req['prompt_ids'], req['output_tokens'])},
                                   {req['request_id']: read_json(args.canary)['expected_token_ids']},
                                   'repacked unfused canary')
                    for label, requests in suite.items():
                        actual = {r['request_id']: oracle_generate(ctx, r['prompt_ids'], r['output_tokens'])
                                  for r in requests}
                        errors = mismatches(actual, ref['oracle'][label])
                        report['reference_parity'][label] = errors
                        write_json(args.out, report)
                        print(f'{variant} | unfused reference parity | {label}: {not errors}', flush=True)
                        if errors:
                            raise RuntimeError(f'Unfused storage reference mismatch: {errors[0]}')
        for label, requests in suite.items():
            family = 'pressure' if label.startswith('pressure') else 'burst'
            group = report['workloads'][label]
            for trial in range(1, args.trials+1):
                print(f'{variant} | {label} | trial {trial}/{args.trials}', flush=True)
                tracked = None
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    tracked = TrackedFactory(lambda c: make_phase_f(c, variant, base=args.base))
                    result = run_replay(factory=tracked, context=ctx, requests=requests, workload=family)
                    engine = tracked.finish()
                    stats = engine.get_stats()
                    del engine
                    if family == 'pressure' and 'worst_step_trace' in stats:
                        stats['driver_worst_steady_gap_trace'] = driver_worst_steady_gap_trace(result, requests, stats)
                    expected = ref['oracle'][label]
                    errors = mismatches(result['token_ids'], expected)
                    metrics = validate_trial(result, requests, family, f'{variant}/{label}/{trial}')
                    metrics['exact_request_fraction'] = sum(result['token_ids'].get(rid) == ids
                                                            for rid, ids in expected.items())/len(expected)
                    errors.extend(phase_f_errors(variant, opts, stats, result['token_ids']))
                    group['trials'].append(result)
                    group['metrics'].append(metrics)
                    group['internal_stats'].append(stats)
                    group['errors'].append(errors)
                    print(json.dumps(metrics), flush=True)
                    if errors:
                        failed = True
                        print('FIRST ERROR:', errors[0], flush=True)
                except Exception as exc:
                    failed = True
                    group['exceptions'].append(dict(trial=trial, error=repr(exc), traceback=traceback.format_exc()))
                    print('REPLAY FAILED:', repr(exc), flush=True)
                finally:
                    del tracked
                    write_json(args.out, report)
                if failed and args.fail_fast:
                    return 1
    except Exception as exc:
        report['worker_error'] = dict(error=repr(exc), traceback=traceback.format_exc())
        write_json(args.out, report)
        print(report['worker_error']['traceback'], flush=True)
        return 1
    return int(failed)


def run_suite(args):
    args.suite = args.command
    labels = case_labels(args.suite, args.seed)
    result = dict(settings=dict(command=args.suite, trials=args.trials, variants=args.variants,
                                case_labels=labels, seed=args.seed, base=args.base,
                                experiments={v: asdict(options(v, args.base)) for v in args.variants}),
                  fingerprints=fingerprints(args), workloads={w: {v: empty_group() for v in args.variants}
                                                              for w in labels}, workers={}, complete=False)
    write_json(args.out, result)
    common = ['--suite', args.suite, '--inputs', str(args.inputs), '--canary', str(args.canary),
              '--seed', *map(str, args.seed), '--trials', str(args.trials), '--base', args.base]
    with tempfile.TemporaryDirectory(prefix='phase-f-') as directory:
        root = Path(directory)
        reference = root/'oracle.json'
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'oracle', *common,
                        '--out', str(reference)], check=True)
        data = read_json(reference)
        result.update(environment=data['environment'], pinned_oracle=data['pinned_canary_exact'],
                      oracle_token_ids=data['oracle'])
        write_json(args.out, result)
        for variant in args.variants:
            print(f'\n=== Isolated worker: {variant} ===', flush=True)
            path = root/'worker.json'
            path.unlink(missing_ok=True)
            cmd = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', *common,
                   '--variant', variant, '--reference', str(reference), '--out', str(path)]
            if args.fail_fast:
                cmd.append('--fail-fast')
            status = subprocess.run(cmd).returncode
            info = read_json(path) if path.exists() else {}
            groups = info.pop('workloads', {})
            result['workers'][variant] = {**info, 'returncode': status}
            for label, group in groups.items():
                result['workloads'][label][variant] = group
            write_json(args.out, result)
            if status and args.fail_fast:
                break
    result['exact_variants'] = exact_variants(result)
    result['complete'] = (len(result['workers']) == len(args.variants)
                          and len(result['exact_variants']) == len(args.variants)
                          and all(w['returncode'] == 0 for w in result['workers'].values()))
    write_json(args.out, result)
    summarize(args.out)
    return int(not result['complete'])


def summary_rows(report):
    rows = []
    for label, groups in report['workloads'].items():
        base = groups.get(FROZEN, {}).get('metrics', [])
        primary = 'p95_worst_gap_ms' if label.startswith('pressure') else 'p95_ttft_ms'
        for variant, group in groups.items():
            metrics = group['metrics']
            row = dict(workload=label, variant=variant, all_exact=group_exact(group, report['settings']['trials']),
                       trials=len(metrics))
            for k in ('p95_ttft_ms', 'p95_worst_gap_ms', 'makespan_ms', 'output_tokens_per_second',
                      'peak_allocated_mib', 'exact_request_fraction'):
                values = [m[k] for m in metrics if m.get(k) is not None]
                if values:
                    row[k] = statistics.median(values)
            if base and row.get(primary) is not None:
                row['primary_change_vs_d43_pct'] = 100*(row[primary]/max(.001, statistics.median(m[primary] for m in base))-1)
            rows.append(row)
    return rows


def summarize(path):
    report = read_json(path)
    for row in summary_rows(report):
        print(json.dumps(row), flush=True)
    print('Strict exact variants:', exact_variants(report), flush=True)
    print('Complete:', report.get('complete'), flush=True)
    for variant, info in report.get('workers', {}).items():
        if info.get('returncode') != 0:
            print('FAILED WORKER:', variant, info.get('worker_error', info.get('returncode')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('gate', 'bench', 'stress', 'summary', 'oracle', 'worker'))
    p.add_argument('--suite', choices=('gate', 'bench', 'stress'), default='gate')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=[CONTROL, FROZEN, *F1])
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--base', choices=(FROZEN, *F1), default=FROZEN)
    p.add_argument('--seed', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--trials', type=int)
    p.add_argument('--inputs', type=Path, default=Path('public-inputs.json'))
    p.add_argument('--canary', type=Path, default=Path('public-oracle.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path)
    p.add_argument('--fail-fast', action='store_true')
    a = p.parse_args()
    a.trials = a.trials if a.trials is not None else (1 if a.command == 'gate' else 3)
    if a.trials < 1 or len(set(a.seed)) != len(a.seed) or len(set(a.variants)) != len(a.variants):
        p.error('Positive trials and unique seeds/variants required')
    if a.command == 'summary':
        summarize(a.out)
        return 0
    if a.command == 'oracle':
        oracle_worker(a)
        return 0
    if a.command == 'worker':
        if not a.variant or not a.reference:
            p.error('worker requires --variant and --reference')
        return worker(a)
    return run_suite(a)


if __name__ == '__main__':
    raise SystemExit(main())
