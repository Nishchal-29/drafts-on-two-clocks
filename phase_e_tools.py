"""Phase E: frozen adapter, controlled T4 practice run and offline validation.

Run ``python -u phase_e_tools.py run`` after the pinned setup and input
preparation. The official raw file contains only the required trial schema;
independent oracle evidence, metrics and counters live in a separate file.
The ``validate`` command and its helpers need no torch installation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import threading
import traceback
import weakref
from pathlib import Path

from metrics import calculate_metrics
from submission import ABLATION_ENGINE, OPTIMIZED_ENGINE, OPTIMIZED_OPTIONS, make_engine


VARIANTS = ('baseline', 'ablation', 'optimized')
WORKLOADS = ('burst', 'pressure')
TRIALS = 3
REQUEST_FIELDS = {'request_id', 'arrival_ms', 'prompt_ids', 'output_tokens'}
ENV_FIELDS = ('gpu', 'torch', 'transformers', 'target_revision')
DEFAULT_INPUTS = Path('public-inputs.json')
DEFAULT_CANARY = Path('public-oracle.json')
DEFAULT_OUTPUT = Path('results/practice.json')
DEFAULT_DIAGNOSTICS = Path('results/phase_e_diagnostics.json')


class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    """Replace a snapshot atomically, never leave truncated official JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


class CheckedEngine:
    """Apply the same adapter contract to every variant, including warmup.

    This wrapper sees only released arrivals. Tokens are forwarded immediately
    (no buffering, future requests, oracle tokens, or metric cohort labels).
    """
    def __init__(self, engine):
        self.engine = engine
        self.budgets = {}
        self.committed = {}
        self.steps = 0

    def step(self, arrivals, emit):
        for req in arrivals:
            require(set(req) == REQUEST_FIELDS, 'Unexpected request fields in adapter input')
            rid = req['request_id']
            require(type(rid) is str and rid not in self.budgets, 'Invalid/duplicate release')
            require(type(req['output_tokens']) is int and req['output_tokens'] > 0, 'Invalid token budget')
            self.budgets[rid] = req['output_tokens']
            self.committed[rid] = 0
        counts = {}
        in_step = True
        owner = threading.get_ident()

        def checked(rid, token):
            require(in_step and threading.get_ident() == owner, 'Emission outside synchronous step')
            require(type(rid) is str and rid in self.budgets, 'Emission for unreleased request')
            require(type(token) is int and token >= 0, 'Token must be a nonnegative Python int')
            counts[rid] = counts.get(rid, 0) + 1
            require(counts[rid] <= 8, f'More than eight commits in a step: {rid}')
            self.committed[rid] += 1
            require(self.committed[rid] <= self.budgets[rid], f'Token budget exceeded: {rid}')
            emit(rid, token)

        self.steps += 1
        try:
            self.engine.step(arrivals, checked)
        finally:
            in_step = False

    def check_complete(self):
        require(self.committed == self.budgets and bool(self.budgets), 'Incomplete replay/warmup')
        require(not getattr(self.engine, 'has_work', False), 'Unfinished engine work after final commit')
        require(not getattr(self.engine, 'active', None) and not getattr(self.engine, 'waiting', None),
                'Unreleased requests after final commit')
        cache = getattr(self.engine, 'cache', None)
        if cache is not None:
            require(not cache.owned_slots and not any(cache.seq_lens) and not cache.in_forward,
                    'Unreleased KV state after final commit')
        proposer = getattr(self.engine, 'proposer', None)
        if proposer is not None:
            require(not proposer.local, 'Finished request n-gram index not released')


def check_fresh_engine(engine):
    """Check logical freshness outside the timed region (no GPU copies)."""
    require(not getattr(engine, 'active', None) and not getattr(engine, 'waiting', None),
            'Nonempty queue or active map at factory creation')
    require(getattr(engine, 'steps', 0) == 0, 'Engine steps not reset')
    cache = getattr(engine, 'cache', None)
    if cache is not None:
        require(not cache.owned_slots and not any(cache.seq_lens) and not cache.in_forward,
                'Logical KV state not reset')
        require(cache.free_slots == set(range(cache.max_active)), 'KV free slots not reset')
    prefix = getattr(engine, 'prefix_cache', None)
    if prefix is not None:
        require(prefix.num_blocks == 0 and not prefix.children, 'Prefix cache leaked across replays')
    proposer = getattr(engine, 'proposer', None)
    if proposer is not None:
        require(not proposer.local and not proposer.corpus, 'N-gram state leaked across replays')
    require(not getattr(engine, 'last_emit_ms', None) and not getattr(engine, '_pending_observations', None),
            'Emission or pending observation state leaked across replays')
    require(not getattr(engine, '_previous_step_ran_prefill', False), 'Cooldown state leaked across replays')
    executor = getattr(engine, 'executor', None)
    if executor is not None:
        require(all(getattr(executor, name, 0) == 0 for name in ('prefill_calls', 'decode_calls', 'verify_calls')),
                'Executor counters not reset')


class TrackedFactory:
    """The driver must call the factory separately for warmup and measurement."""
    def __init__(self, factory):
        self.factory = factory
        self.latest = None
        self.previous = None
        self.created = 0

    def __call__(self, context):
        if self.latest is not None:
            self.latest.check_complete()
            self.latest = None  # release warmup before resetting shared graph buffers
        engine = self.factory(context)
        require(self.previous is None or self.previous() is not engine, 'Factory returned the old engine')
        check_fresh_engine(engine)
        self.previous = weakref.ref(engine)
        self.latest = CheckedEngine(engine)
        self.created += 1
        return self.latest

    def finish(self):
        require(self.created == 2 and self.latest is not None, 'Expected warmup and fresh timed engine')
        self.latest.check_complete()
        engine = self.latest.engine
        self.latest = None
        return engine


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_environment(environment, canary):
    expected = {k: canary['revision' if k == 'target_revision' else k] for k in ENV_FIELDS}
    require(all(environment.get(k) == v for k, v in expected.items()),
            f'Environment does not match pinned oracle: {environment!r}')


def compare_tokens(actual, expected, label):
    require(set(actual) == set(expected), f'{label}: request ID mismatch')
    for rid, ids in expected.items():
        got = actual[rid]
        if got != ids:
            offset = next((i for i, (a, b) in enumerate(zip(got, ids)) if a != b), min(len(got), len(ids)))
            raise ValidationError(f'{label}: {rid} mismatch at token {offset}: '
                                  f'actual={got[offset:offset+1]}, expected={ids[offset:offset+1]}, '
                                  f'lengths={len(got)}/{len(ids)}')


def validate_trial(trial, requests, workload, label):
    """Validate the required raw trial fields, timestamps, and release rules."""
    reqs = {r['request_id']: r for r in requests}
    require(len(reqs) == len(requests) and bool(reqs), f'{label}: invalid fixture IDs')
    ids = trial.get('token_ids')
    arrivals = trial.get('scheduled_arrival_ms')
    commits = trial.get('commit_ms')
    for field, values in [('token_ids', ids), ('scheduled_arrival_ms', arrivals), ('commit_ms', commits)]:
        require(isinstance(values, dict) and set(values) == set(reqs), f'{label}: bad {field} request IDs')
    peak = trial.get('peak_allocated_mib')
    require(number(peak) and peak >= 0, f'{label}: invalid peak VRAM')
    for rid, req in reqs.items():
        budget = req['output_tokens']
        require(isinstance(ids[rid], list) and len(ids[rid]) == budget and
                all(type(t) is int and t >= 0 for t in ids[rid]), f'{label}: invalid tokens for {rid}')
        times = commits[rid]
        arrival = arrivals[rid]
        require(number(arrival) and arrival >= 0, f'{label}: invalid scheduled time for {rid}')
        require(isinstance(times, list) and len(times) == budget and
                all(number(t) and arrival <= t <= 90_000 for t in times), f'{label}: invalid commit times for {rid}')
        require(all(a <= b for a, b in zip(times, times[1:])), f'{label}: nonmonotonic commits for {rid}')
    trigger = 0.0
    if workload == 'pressure':
        steady = [r['request_id'] for r in requests if r.get('steady', False)]
        require(len(steady) == 4 and all(len(commits[rid]) >= 4 for rid in steady), f'{label}: invalid steady streams')
        trigger = min(commits[rid][3] for rid in steady)
    for rid, req in reqs.items():
        expected_arrival = req['arrival_ms']
        if workload == 'pressure' and not req.get('steady', False):
            expected_arrival += trigger
        require(math.isclose(arrivals[rid], expected_arrival, rel_tol=0, abs_tol=1e-6),
                f'{label}: scheduled release mismatch for {rid}')
    require(max(t[-1] for t in commits.values()) > min(arrivals.values()), f'{label}: zero makespan')
    return calculate_metrics(trial, requests)


def validate_practice(report, inputs, canary, oracle=None):
    """Strict offline validator; independent oracle optional for external JSON."""
    check_environment(report.get('environment', {}), canary)
    require(set(report.get('workloads', {})) == set(WORKLOADS), 'Expected exactly burst and pressure')
    require(set(inputs) == set(WORKLOADS), 'Invalid public-inputs workloads')
    require(oracle is None or set(oracle) == set(WORKLOADS), 'Invalid independent oracle workloads')
    all_metrics = {}
    for workload in WORKLOADS:
        groups = report['workloads'][workload]
        require(set(groups) == set(VARIANTS), f'{workload}: expected baseline, optimized, ablation')
        for variant in VARIANTS:
            require(isinstance(groups[variant].get('trials'), list) and len(groups[variant]['trials']) == TRIALS,
                    f'{workload}/{variant}: expected exactly three trials')
        expected = groups['baseline']['trials'][0]['token_ids']
        if oracle is not None:
            compare_tokens(expected, oracle[workload], f'{workload}/baseline/independent oracle')
        all_metrics[workload] = {}
        for variant in VARIANTS:
            all_metrics[workload][variant] = []
            for i, trial in enumerate(groups[variant]['trials'], 1):
                label = f'{workload}/{variant}/trial {i}'
                m = validate_trial(trial, inputs[workload], workload, label)
                compare_tokens(trial['token_ids'], expected, label)
                m['exact_request_fraction'] = 1.0
                all_metrics[workload][variant].append(m)
    return summarize_metrics(all_metrics)


def summarize_metrics(all_metrics):
    rows = []
    for workload in WORKLOADS:
        medians = {}
        for variant in VARIANTS:
            group = all_metrics[workload][variant]
            medians[variant] = {key: statistics.median([m[key] for m in group if m.get(key) is not None])
                                for key in group[0] if any(m.get(key) is not None for m in group)}
        base = medians['baseline']
        primary = 'p95_ttft_ms' if workload == 'burst' else 'p95_worst_gap_ms'
        for variant in VARIANTS:
            med = medians[variant]
            makespan_ratio = med['makespan_ms'] / base['makespan_ms']
            ttft_ratio = med['p95_ttft_ms'] / max(.001, base['p95_ttft_ms'])
            eligible = (med['exact_request_fraction'] == 1.0 and makespan_ratio <= 1.25 and
                        (workload != 'pressure' or ttft_ratio <= 1.25))
            speedup = base[primary] / max(.001, med[primary])
            rows.append(dict(workload=workload, variant=variant, trials=TRIALS, **med,
                             primary_metric=primary, primary_speedup_vs_baseline=speedup,
                             makespan_ratio_vs_baseline=makespan_ratio,
                             ttft_ratio_vs_baseline=ttft_ratio, latency_eligible=eligible,
                             public_trace_latency_points_proxy=20 * min(1, speedup/2) if eligible else 0.0))
    return rows


def print_summary(rows):
    print('\nThree-trial medians (public practice, not hidden judge scores):', flush=True)
    for row in rows:
        print(json.dumps(row), flush=True)


def run(args):
    import torch
    import transformers
    from practice import run_replay
    from src.baseline import BaselineEngine
    from src.model import load_context, TARGET, TARGET_REVISION
    from src.cuda_graph_decoder import clear_shared_graph_runtimes
    from tests.oracle import oracle_generate
    from phase_d_tools import telemetry_errors, driver_worst_steady_gap_trace

    inputs, canary = read_json(args.inputs), read_json(args.canary)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Select one Colab T4')
    require(torch.cuda.get_device_capability(0) == (7, 5) and torch.cuda.get_device_name(0).endswith('T4'), 'Pinned T4 required')
    environment = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                       transformers=transformers.__version__, target_revision=TARGET_REVISION)
    check_environment(environment, canary)
    require(canary['target'] == TARGET and canary['dtype'] == 'float16', 'Pinned oracle target/dtype mismatch')
    ctx = load_context()
    require(next(ctx.target.parameters()).dtype == torch.float16 and not ctx.target.training, 'Expected FP16 eval target')

    report = dict(environment=environment, workloads={w: {v: {'trials': []} for v in VARIANTS} for w in WORKLOADS})
    diagnostic = dict(environment=environment, settings=dict(trials=TRIALS, baseline='serial FIFO / 128-token prefill',
                      ablation=ABLATION_ENGINE, optimized=OPTIMIZED_ENGINE, optimized_options=dict(OPTIMIZED_OPTIONS),
                      input_sha256=sha256(args.inputs), canary_sha256=sha256(args.canary)),
                      pinned_canary={}, oracle_token_ids={}, workloads={w: {v: {'metrics': [], 'internal_stats': []} for v in VARIANTS} for w in WORKLOADS})
    partial = args.out.with_name(args.out.stem + '.partial.json')
    last_profile = None

    def clear(variant):
        nonlocal last_profile
        profile = 'serial' if variant == 'baseline' else 'q1-840'
        # Don't include an unused graph/static KV allocation in the baseline's
        # peak memory. Equal graph profiles may share compiled code/buffers;
        # their factory resets contents and all replay-local metadata.
        if profile != last_profile:
            clear_shared_graph_runtimes(ctx.target)
        last_profile = profile
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def replay(variant, requests, workload):
        clear(variant)
        factory = BaselineEngine if variant == 'baseline' else lambda c: make_engine(c, variant)
        tracked = TrackedFactory(factory)
        result = run_replay(factory=tracked, context=ctx, requests=requests, workload=workload)
        engine = tracked.finish()
        if hasattr(engine, 'get_stats'):
            stats = engine.get_stats()
        else:
            ex = engine.executor
            stats = dict(prefill_calls=ex.prefill_calls, decode_calls=ex.decode_calls,
                         total_target_forwards=ex.prefill_calls + ex.decode_calls)
        if workload == 'pressure' and 'worst_step_trace' in stats:
            stats['driver_worst_steady_gap_trace'] = driver_worst_steady_gap_trace(result, requests, stats)
        # Keep this separate from checks so a measured failure can be retained
        # in the partial artifact before aborting the run.
        shared_config_ok = (variant == 'baseline' or
                            (engine.active_chunk == 256 and engine.idle_chunk == 512 and engine.immediate and
                             engine.prefix_cache is not None and engine.cache.max_seq_len == 840))
        return result, stats, shared_config_ok

    def check_variant(variant, result, stats, shared_config_ok):
        require(shared_config_ok, 'Phase C shared mechanisms changed')
        if variant == 'optimized':
            failures = telemetry_errors(OPTIMIZED_ENGINE, stats, result['token_ids'])
            require(not failures, f'Optimized telemetry failure: {failures}')
            for name, value in OPTIMIZED_OPTIONS.items():
                require(name in stats and stats[name] == value, f'Frozen optimized setting changed: {name}')
            require(stats['temporal_mode'] == 'cooldown' and stats['speculation_mode'] == 'local' and
                    stats['prefill_aware'] and stats['early_emit'] and not stats['defer_recheck_prefill'] and
                    stats['defer_readmitted_recheck_prefill'], 'Frozen cooldown behavior changed')
        elif variant == 'ablation':
            require(stats['verify_calls'] == stats['graph_verify_calls'] == 0 and
                    stats['decode_calls'] == stats['graph_decode_calls'], 'Ablation must be Q=1 graph only')

    def snapshot(error=None):
        write_json(partial, dict(status='incomplete', error=error, practice=report, diagnostics=diagnostic))

    try:
        # Unscored pinned canary through the independent oracle and all actual
        # factories. This is outside the official 18 timed practice records.
        req = canary['request']
        expected = {req['request_id']: canary['expected_token_ids']}
        ref = oracle_generate(ctx, req['prompt_ids'], req['output_tokens'])
        compare_tokens({req['request_id']: ref}, expected, 'pinned independent oracle')
        diagnostic['pinned_canary']['independent_oracle_exact'] = True
        for variant in VARIANTS:
            result, stats, config_ok = replay(variant, [req], 'burst')
            check_variant(variant, result, stats, config_ok)
            validate_trial(result, [req], 'burst', f'canary/{variant}')
            compare_tokens(result['token_ids'], expected, f'canary/{variant}')
            diagnostic['pinned_canary'][variant] = True
            print(f'Pinned canary | {variant}: exact', flush=True)
        snapshot()

        for workload in WORKLOADS:
            requests = inputs[workload]
            print(f'\n{workload.upper()}: generating independent greedy oracle...', flush=True)
            expected = {}
            for r in requests:
                expected[r['request_id']] = oracle_generate(ctx, r['prompt_ids'], r['output_tokens'])
                print(f"Independent oracle: {r['request_id']} ({len(expected)}/{len(requests)})", flush=True)
            diagnostic['oracle_token_ids'][workload] = expected
            # Each variant appears in each position once. Reverse family order
            # to reduce systematic first-run timing bias.
            names = list(VARIANTS if workload == 'burst' else reversed(VARIANTS))
            for i in range(TRIALS):
                for variant in names[i:] + names[:i]:
                    label = f'{workload}/{variant}/trial {i+1}'
                    print(f'\n{label}', flush=True)
                    result, stats, config_ok = replay(variant, requests, workload)
                    # Preserve measured raw output even when correctness fails.
                    report['workloads'][workload][variant]['trials'].append(result)
                    diagnostic['workloads'][workload][variant]['internal_stats'].append(stats)
                    check_variant(variant, result, stats, config_ok)
                    metrics = validate_trial(result, requests, workload, label)
                    compare_tokens(result['token_ids'], expected, label)
                    metrics['exact_request_fraction'] = 1.0
                    diagnostic['workloads'][workload][variant]['metrics'].append(metrics)
                    print(json.dumps(metrics), flush=True)
                    print('Counters:', json.dumps({k: stats[k] for k in ('prefill_calls', 'decode_calls', 'verify_calls',
                          'q1_recheck_calls', 'serial_target_calls', 'total_target_forwards', 'gate_reason_counts') if k in stats}), flush=True)
                    snapshot()

        rows = validate_practice(report, inputs, canary, diagnostic['oracle_token_ids'])
        diagnostic['summary'] = rows
        diagnostic['validation'] = dict(status='passed', exact_replays=18, total_replays=18,
                                        fresh_state_checked=True, independent_oracle_checked=True,
                                        baseline_comparison_checked=True)
        # Match evidence to exact official bytes; no stale sidecar may certify
        # a different practice run. Do not publish incomplete raw output.
        raw_text = json.dumps(report, indent=2, allow_nan=False) + '\n'
        diagnostic['practice_sha256'] = hashlib.sha256(raw_text.encode('utf-8')).hexdigest()
        # Explicit newline bytes keep the hash platform-independent.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_name(args.out.name + '.tmp')
        temp.write_bytes(raw_text.encode('utf-8'))
        write_json(args.diagnostics, diagnostic)
        temp.replace(args.out)
        partial.unlink(missing_ok=True)
        print_summary(rows)
        print(f'\nAll 18/18 replays exact. Saved {args.out} and {args.diagnostics}', flush=True)
    except Exception as exc:
        snapshot(error=dict(message=str(exc), traceback=traceback.format_exc()))
        print(f'FAILED: {exc}. Partial evidence saved to {partial}; no incomplete practice.json published.', flush=True)
        raise


def validate(args):
    report, inputs, canary = read_json(args.out), read_json(args.inputs), read_json(args.canary)
    oracle = None
    if args.diagnostics.exists():
        diag = read_json(args.diagnostics)
        require(diag.get('practice_sha256') == sha256(args.out), 'Diagnostics do not match practice.json')
        require(diag['settings']['input_sha256'] == sha256(args.inputs) and
                diag['settings']['canary_sha256'] == sha256(args.canary), 'Diagnostics fixture fingerprints differ')
        validation = diag.get('validation', {})
        require(diag.get('environment') == report['environment'] and
                validation.get('status') == 'passed' and
                validation.get('exact_replays') == validation.get('total_replays') == 18 and
                all(diag.get('pinned_canary', {}).get(k) is True for k in ('independent_oracle_exact', *VARIANTS)),
                'Missing successful independent oracle/canary evidence')
        oracle = diag['oracle_token_ids']
    rows = validate_practice(report, inputs, canary, oracle)
    print_summary(rows)
    print('All 18/18 raw replays match the baseline' + (' and saved independent oracle.' if oracle is not None else '. No independent oracle sidecar supplied.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'validate'))
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--canary', type=Path, default=DEFAULT_CANARY)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--diagnostics', type=Path, default=DEFAULT_DIAGNOSTICS)
    args = parser.parse_args()
    partial = args.out.with_name(args.out.stem + '.partial.json')
    if len({p.resolve() for p in (args.inputs, args.canary, args.out, args.diagnostics, partial)}) != 5:
        parser.error('Input, canary, output, diagnostics and partial paths must differ')
    if args.command == 'run':
        run(args)
    else:
        validate(args)


if __name__ == '__main__':
    main()
