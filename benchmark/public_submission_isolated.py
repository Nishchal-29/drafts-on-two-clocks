"""Final public release retry: one fresh process and one graph bank per variant.

Reuse the manifest-pinned numerical checkpoint, replay driver, exactness checks
and release limits. The parent never loads the model or initializes CUDA.
Run from the repository root with -m benchmark.public_submission_isolated.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from benchmark import public_submission as frozen
from phase_e_tools import (
    TRIALS, VARIANTS, WORKLOADS, compare_tokens, print_summary, read_json,
    require, sha256, validate_practice, validate_trial, write_json,
)


ROOT = frozen.ROOT
RESULTS = ROOT / 'results'
MODULE = 'benchmark.public_submission_isolated'
MODE = 'isolated-variant-workers-v1'
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
SEED = 20270101
TELEMETRY_FIELDS = ('clocks.current.sm', 'temperature.gpu', 'power.draw', 'clocks.current.memory')
DEFAULT_WORKER_COOLDOWN_S = 25.0


def runner_digest():
    return sha256(Path(__file__).resolve())


def worker_order(seed):
    """Randomize F.12 variants while keeping long-running baseline last to avoid thermal skew."""
    non_baseline = [v for v in VARIANTS if v != 'baseline']
    random.Random(seed).shuffle(non_baseline)
    return non_baseline + [v for v in VARIANTS if v == 'baseline']


def workload_order(first, trial):
    order = (first, next(f for f in WORKLOADS if f != first))
    return order if trial % 2 == 0 else order[::-1]


def paths_for(diagnostics):
    return dict(partial=diagnostics.with_name(diagnostics.stem + '.partial.json'),
                candidate=diagnostics.with_name(diagnostics.stem + '.practice_candidate.json'),
                workers=diagnostics.with_name(diagnostics.stem + '.workers'))


def check_output_slot(out):
    """Only the verified pre-freeze D.4.3 practice file may be replaced."""
    if out.exists():
        snapshot = read_json(ROOT / 'archive/pre_f12_freeze_manifest.json')
        require(out.resolve() == (RESULTS / 'practice.json').resolve() and
                snapshot['files'].get('results/practice.json') == sha256(out),
                'Refusing to replace non-historical output; choose a fresh --out')


def preflight(args):
    paths = (args.qualification, args.diagnostics, args.out)
    derived = paths_for(args.diagnostics)
    all_paths = (*paths, *derived.values(), args.out.with_name(args.out.name + '.tmp'))
    require(len({p.resolve() for p in all_paths}) == len(all_paths) and all(
        p.resolve().is_relative_to(RESULTS.resolve()) for p in all_paths),
        'Use distinct qualification, diagnostics and output paths under results/')
    require(not any(p.resolve().is_relative_to(derived['workers'].resolve()) for p in paths),
            'Inputs and output must not be inside the new worker evidence directory')
    require(args.qualification.is_file(), 'Numerical checkpoint missing; copy it from Colab or run numerical once')
    require(1.5 <= args.cooldown_s <= 10, 'Cooldown must be 1.5-10 seconds')
    worker_cooldown_s = getattr(args, 'worker_cooldown_s', 0.0)
    require(0.0 <= worker_cooldown_s <= 120.0, 'Worker cooldown must be 0-120 seconds')
    if args.stage == 'benchmark' and args.worker is None:
        require(not args.diagnostics.exists() and all(not p.exists() for p in derived.values()) and
                not args.out.with_name(args.out.name + '.tmp').exists(),
                'Refusing to overwrite evidence; choose a fresh --diagnostics path')
        check_output_slot(args.out)
    return derived


def gpu_telemetry():
    """Best-effort telemetry, never called inside a timed replay."""
    try:
        proc = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=' + ','.join(TELEMETRY_FIELDS),
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        if proc.returncode:
            return dict(ok=False, error=proc.stderr.strip() or 'nvidia-smi failed')
        fields = [v.strip() for v in proc.stdout.strip().split(',')]
        if len(fields) != len(TELEMETRY_FIELDS):
            return dict(ok=False, error='Unexpected nvidia-smi output', raw=proc.stdout.strip())
        values = {}
        for key, value in zip(TELEMETRY_FIELDS, fields):
            try:
                number = float(value)
                values[key] = number if math.isfinite(number) else None
            except ValueError:
                values[key] = None
        return dict(ok=all(v is not None for v in values.values()), values=values)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(ok=False, error=str(exc))


def cool_between_workers(target_temp_c, max_wait_s, tolerance_c=2.0, poll_s=2.0):
    """Wait between isolated workers until GPU temperature returns near the initial baseline."""
    if max_wait_s <= 0 or target_temp_c is None:
        return dict(waited_s=0.0, target_temp_c=target_temp_c, tolerance_c=tolerance_c, telemetry=None)
    snap = gpu_telemetry()
    if not snap.get('ok'):
        return dict(waited_s=0.0, target_temp_c=target_temp_c, tolerance_c=tolerance_c, telemetry=snap)
    start = time.monotonic()
    deadline = start + max_wait_s
    while snap.get('ok') and snap['values']['temperature.gpu'] > target_temp_c + tolerance_c:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_s, remaining))
        snap = gpu_telemetry()
    return dict(waited_s=round(time.monotonic() - start, 3), target_temp_c=target_temp_c,
                tolerance_c=tolerance_c, telemetry=snap)


def owner_check(row, variant, previous):
    """One construction only: two new replay leases per call, not a new bank.

    practice.run_replay creates a warmup engine and then a timed engine. The
    generation must advance by exactly two; the capture identity/plan/timing
    must stay unchanged. Baseline workers must never construct an F.12 owner.
    """
    before = row['host_timing']['owner_before']
    after = row['host_timing']['owner_after']
    if variant == 'baseline':
        require(before is None and after is None, 'Baseline contaminated by F.12 runtime')
        return None
    require(before is not None and before == after, 'Graph owner changed during measurement')
    require(before['inventory']['graph_count'] == 57, 'Expected frozen 57-graph bank')
    require(before['inventory'] == row['stats']['release_inventory'], 'Replay and graph owner inventory disagree')
    require(before['generation'] == (2 if previous is None else previous['generation'] + 2),
            'Graph bank recreated or unexpected lease count between replays')
    if previous is not None:
        require({k: v for k, v in before.items() if k != 'generation'} ==
                {k: v for k, v in previous.items() if k != 'generation'}, 'Graph bank changed between replays')
    return after


def run_one(ctx, variant, case, label, cooldown, previous, *, known_coverage=False):
    """Pinned replay unchanged; bracket the whole call including driver warmup.

    Pass zero to the pinned driver's final sleep, then sample telemetry before
    our own cooldown. Its measured timer, fresh-state checks and GC are intact.
    """
    before = gpu_telemetry()
    try:
        row = frozen.replay(ctx, variant, case['requests'], case['expected'], label, 0.,
                            known_coverage=known_coverage, ref=case if variant == 'optimized' else None)
        row['gpu_telemetry'] = dict(before=before, after=gpu_telemetry(), scope='outside-driver-replay')
        return row, owner_check(row, variant, previous)
    finally:
        time.sleep(cooldown)


def run_worker(args, ref, digest, qualification_digest, source_digest, path):
    from src.execution.f12_runtime import runtime_info

    variant = args.worker
    first = args.first_workload
    report = dict(mode=MODE, complete=False, variant=variant, pid=os.getpid(),
                  manifest_sha256=digest, qualification_sha256=qualification_digest,
                  runner_sha256=source_digest, first_workload=first, cooldown_s=args.cooldown_s,
                  canary=None, warmups={}, trials={f: [] for f in WORKLOADS}, owner_final=None)
    write_json(path, report)
    try:
        ctx, env = frozen.setup(ref)
        require(runtime_info() is None, 'Worker started with a resident F.12 bank')
        report['environment'] = env
        report['device_after_load'] = frozen.gpu_snapshot()
        report['thread_environment'] = {k: os.environ.get(k) for k in THREAD_ENV}
        owner = None
        row, owner = run_one(ctx, variant, ref['cases']['canary'], 'canary', args.cooldown_s, owner)
        report['canary'] = row
        write_json(path, report)
        for family in workload_order(first, 0):
            print('DISCARDED WARMUP', variant, family, flush=True)
            row, owner = run_one(ctx, variant, ref['cases'][family], family + '/warmup', args.cooldown_s,
                                 owner, known_coverage=True)
            report['warmups'][family] = row
            write_json(path, report)
        report['device_after_warmups'] = frozen.gpu_snapshot()
        for trial in range(TRIALS):
            for family in workload_order(first, trial):
                print('TIMED', variant, family, f'{trial+1}/{TRIALS}', flush=True)
                row, owner = run_one(ctx, variant, ref['cases'][family], family + f'/trial-{trial+1}',
                                     args.cooldown_s, owner, known_coverage=True)
                row['trial'] = trial + 1
                report['trials'][family].append(row)
                write_json(path, report)
        require(runtime_info() == owner, 'Worker runtime changed after final replay')
        report.update(complete=True, owner_final=owner)
        write_json(path, report)
        print('WORKER COMPLETE', variant, '6/6 timed exact; graph bank stable', flush=True)
        # Process exit owns all cleanup. Never tear down then recapture in a worker.
    except BaseException as exc:
        report.update(complete=False, error=str(exc), traceback=traceback.format_exc())
        write_json(path, report)
        raise


def validate_row(row, ref, variant, family, previous, *, known_coverage):
    case = ref['cases'][family]
    require(row['exact'] is True, f'{variant}/{family}: failed exactness')
    metrics = validate_trial(row['result'], case['requests'], 'burst' if family == 'canary' else family,
                             f'{variant}/{family}/isolated')
    compare_tokens(row['result']['token_ids'], case['expected'], f'{variant}/{family}/isolated')
    frozen.check_stats(row['stats'], variant, case['requests'], case if variant == 'optimized' else None,
                       known_coverage=known_coverage)
    metrics['exact_request_fraction'] = 1.
    metrics['peak_reserved_mib'] = row['host_timing']['after']['peak_reserved_mib']
    require(metrics == row['metrics'], f'{variant}/{family}: metrics differ from raw result')
    require(set(row['gpu_telemetry']) == {'before', 'after', 'scope'}, 'Missing replay telemetry')
    return owner_check(row, variant, previous)


def validate_worker(report, ref, variant, first, digest, qualification_digest, source_digest, cooldown):
    require(report['complete'] is True and report['mode'] == MODE and report['variant'] == variant and
            report['first_workload'] == first and report['cooldown_s'] == cooldown and
            report['manifest_sha256'] == digest and report['qualification_sha256'] == qualification_digest and
            report['runner_sha256'] == source_digest and report['environment'] == ref['environment'],
            'Worker identity or qualification mismatch')
    require(type(report['pid']) is int and report['pid'] > 0, 'Invalid worker process identifier')
    require(report['thread_environment'] == dict.fromkeys(THREAD_ENV, '1'), 'Worker CPU thread environment changed')
    require(set(report['warmups']) == set(WORKLOADS) == set(report['trials']), 'Missing worker public workloads')
    require(all(len(v) == TRIALS for v in report['trials'].values()), 'Worker must have exactly three timed trials per workload')
    owner = validate_row(report['canary'], ref, variant, 'canary', None, known_coverage=False)
    for family in workload_order(first, 0):
        owner = validate_row(report['warmups'][family], ref, variant, family, owner, known_coverage=True)
    for index in range(TRIALS):
        for family in workload_order(first, index):
            row = report['trials'][family][index]
            require(row['trial'] == index + 1, 'Duplicate or unordered timed trial')
            owner = validate_row(row, ref, variant, family, owner, known_coverage=True)
    require(owner == report['owner_final'], 'Graph owner final state mismatch')


def merge_worker(report, diagnostic, worker):
    variant = worker['variant']
    require(variant not in diagnostic['canary'], 'Duplicate worker variant')
    diagnostic['canary'][variant] = worker['canary']['exact']
    for family in WORKLOADS:
        rows = worker['trials'][family]
        diagnostic['workloads'][family][variant] = rows
        report['workloads'][family][variant]['trials'] = [r['result'] for r in rows]


def assemble(ref, digest, qualification_digest, source_digest, args):
    worker_cooldown_s = getattr(args, 'worker_cooldown_s', 0.0)
    report = dict(environment=ref['environment'],
                  workloads={f: {v: dict(trials=[]) for v in VARIANTS} for f in WORKLOADS})
    diagnostic = dict(stage='benchmark', mode=MODE, complete=False, release_ready=False,
                      manifest_sha256=digest, qualification_sha256=qualification_digest,
                      runner_sha256=source_digest, environment=ref['environment'],
                      settings=dict(trials=TRIALS, optimized=frozen.OPTIMIZED, ablation=frozen.ABLATION,
                                    optimized_options=dict(frozen.OPTIONS), input_sha256=sha256(frozen.INPUTS),
                                    canary_sha256=sha256(frozen.CANARY), seed=args.seed, cooldown_s=args.cooldown_s,
                                    worker_cooldown_s=worker_cooldown_s, warmups_per_workload=1,
                                    workers_per_variant=1),
                      worker_order=worker_order(args.seed), workers=[], canary={},
                      oracle_token_ids={f: ref['cases'][f]['expected'] for f in WORKLOADS},
                      workloads={f: {v: [] for v in VARIANTS} for f in WORKLOADS})
    return report, diagnostic


def finalize(report, diagnostic, ref):
    rows = validate_practice(report, read_json(frozen.INPUTS), read_json(frozen.CANARY), diagnostic['oracle_token_ids'])
    require(len(diagnostic['workers']) == len(VARIANTS) and set(diagnostic['canary']) == set(VARIANTS) and
            all(diagnostic['canary'].values()), 'Missing isolated worker/canary evidence')
    diagnostic['summary'] = rows
    diagnostic['timing_review'] = frozen.timing_review(rows, ref, diagnostic['workloads'])
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode('utf-8')
    diagnostic.update(complete=True, exact_replays=len(WORKLOADS)*len(VARIANTS)*TRIALS,
                      practice_sha256=hashlib.sha256(raw).hexdigest(), release_ready=diagnostic['timing_review']['passed'])
    return raw


def benchmark(args, ref, digest, qualification_digest, source_digest, paths):
    report, diagnostic = assemble(ref, digest, qualification_digest, source_digest, args)
    paths['workers'].mkdir(parents=True, exist_ok=False)
    write_json(paths['partial'], diagnostic)
    diagnostics_written = False
    try:
        print('ISOLATED WORKER ORDER', diagnostic['worker_order'], flush=True)
        env = dict(os.environ, **dict.fromkeys(THREAD_ENV, '1'))
        worker_cooldown_s = getattr(args, 'worker_cooldown_s', 0.0)
        target_temp_c = None
        for index, variant in enumerate(diagnostic['worker_order']):
            thermal_wait = None
            if index > 0 and worker_cooldown_s > 0:
                thermal_wait = cool_between_workers(target_temp_c, worker_cooldown_s)
                if thermal_wait['waited_s'] > 0:
                    temp = (thermal_wait['telemetry'] or {}).get('values', {}).get('temperature.gpu')
                    print('INTER-WORKER COOLDOWN', variant, f"waited={thermal_wait['waited_s']}s",
                          f'temp={temp}C', f'target<={target_temp_c}+2C', flush=True)
            first = WORKLOADS[index % len(WORKLOADS)]
            path = paths['workers'] / (variant + '.json')
            cmd = [sys.executable, '-u', '-m', MODULE, '--stage', 'benchmark', '--worker', variant,
                   '--first-workload', first, '--qualification', str(args.qualification),
                   '--diagnostics', str(args.diagnostics), '--out', str(args.out), '--cooldown-s', str(args.cooldown_s),
                   '--manifest-digest', digest, '--qualification-digest', qualification_digest,
                   '--runner-digest', source_digest]
            print('SPAWN', variant, 'first workload:', first, flush=True)
            rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
            require(rc == 0 and path.is_file(), f'{variant} isolated worker failed ({rc}); see {path}')
            worker = read_json(path)
            validate_worker(worker, ref, variant, first, digest, qualification_digest, source_digest, args.cooldown_s)
            if target_temp_c is None:
                before_tel = worker.get('canary', {}).get('gpu_telemetry', {}).get('before', {})
                if before_tel.get('ok'):
                    target_temp_c = before_tel['values'].get('temperature.gpu')
            require(worker['pid'] != os.getpid() and worker['pid'] not in {w['pid'] for w in diagnostic['workers']},
                    'Expected three distinct isolated worker processes')
            merge_worker(report, diagnostic, worker)
            diagnostic['workers'].append(dict(variant=variant, file=path.relative_to(args.diagnostics.parent).as_posix(),
                                              sha256=sha256(path), pid=worker['pid'], first_workload=first,
                                              owner_final=worker['owner_final'], returncode=rc,
                                              thermal_wait=thermal_wait))
            write_json(paths['partial'], diagnostic)
        # Recheck the immutable inputs after the workers, before any publication.
        require(frozen.verified_reference()[1] == digest and sha256(args.qualification) == qualification_digest and
                runner_digest() == source_digest, 'Release evidence or source changed during benchmark')
        raw = finalize(report, diagnostic, ref)
        if not diagnostic['release_ready']:
            with paths['candidate'].open('xb') as handle:
                handle.write(raw)
            diagnostic['candidate_path'] = str(paths['candidate'])
            write_json(args.diagnostics, diagnostic)
            diagnostics_written = True
            print_summary(diagnostic['summary'])
            print('18/18 EXACT; release performance review failed. Official practice.json unchanged:', paths['candidate'], flush=True)
        else:
            check_output_slot(args.out)
            temp = args.out.with_name(args.out.name + '.tmp')
            with temp.open('xb') as handle:
                handle.write(raw)
            write_json(args.diagnostics, diagnostic)
            diagnostics_written = True
            # Use the original release verifier as well as the isolated-worker evidence checks.
            validate_output(argparse.Namespace(qualification=args.qualification, diagnostics=args.diagnostics, out=temp),
                            ref, digest, qualification_digest, source_digest)
            check_output_slot(args.out)
            temp.replace(args.out)
            print('RELEASE VALIDATION PASS; published 18/18 exact:', args.out, flush=True)
    except BaseException as exc:
        diagnostic.update(complete=False, release_ready=False, error=str(exc), traceback=traceback.format_exc())
        write_json(paths['partial'], diagnostic)
        if diagnostics_written:
            # A failed final validator/publication must never leave a ready flag.
            write_json(args.diagnostics, diagnostic)
        raise
    try:
        paths['partial'].unlink(missing_ok=True)
    except OSError as exc:
        print('Final diagnostics written; redundant progress snapshot retained:', exc, flush=True)


def validate_output(args, ref, digest, qualification_digest, source_digest):
    """Revalidate raw official output and the independently recorded workers offline."""
    d = read_json(args.diagnostics)
    require(d['mode'] == MODE and d['runner_sha256'] == source_digest and d['qualification_sha256'] == qualification_digest and
            d['complete'] and d['release_ready'] and d['timing_review']['passed'], 'Isolated release evidence not ready/current')
    require(d['worker_order'] == worker_order(d['settings']['seed']) and
            [w['variant'] for w in d['workers']] == d['worker_order'], 'Worker order/count mismatch')
    require(len({w['pid'] for w in d['workers']}) == len(VARIANTS), 'Worker process identities are not distinct')
    for index, item in enumerate(d['workers']):
        variant = item['variant']
        path = paths_for(args.diagnostics)['workers'] / (variant + '.json')
        require(item['file'] == path.relative_to(args.diagnostics.parent).as_posix() and
                item['sha256'] == sha256(path) and item['returncode'] == 0, 'Missing or changed worker evidence')
        worker = read_json(path)
        first = WORKLOADS[index % len(WORKLOADS)]
        validate_worker(worker, ref, variant, first, digest, qualification_digest, source_digest, d['settings']['cooldown_s'])
        require(item['first_workload'] == first and item['pid'] == worker['pid'] and item['owner_final'] == worker['owner_final'] and
                d['canary'][variant] == worker['canary']['exact'] and
                all(d['workloads'][f][variant] == worker['trials'][f] for f in WORKLOADS), 'Worker diagnostics disagree')
    frozen.validate_output(args, ref, digest)
    require(d['summary'] == validate_practice(read_json(args.out), read_json(frozen.INPUTS), read_json(frozen.CANARY),
                                             {f: ref['cases'][f]['expected'] for f in WORKLOADS}), 'Summary differs from official raw output')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('benchmark', 'validate'), default='benchmark')
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--diagnostics', type=Path, required=True)
    p.add_argument('--out', type=Path, default=RESULTS / 'practice.json')
    p.add_argument('--cooldown-s', type=float, default=1.5)
    p.add_argument('--worker-cooldown-s', type=float, default=DEFAULT_WORKER_COOLDOWN_S)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--worker', choices=VARIANTS, help=argparse.SUPPRESS)
    p.add_argument('--first-workload', choices=WORKLOADS, help=argparse.SUPPRESS)
    for flag in ('manifest-digest', 'qualification-digest', 'runner-digest'):
        p.add_argument('--' + flag, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    for name in ('qualification', 'diagnostics', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    paths = preflight(args)
    ref, digest = frozen.verified_reference()
    qualification_digest = sha256(args.qualification)
    frozen.validate_qualification(args.qualification, ref, digest)
    require(sha256(args.qualification) == qualification_digest, 'Numerical checkpoint changed during validation')
    source_digest = runner_digest()
    if args.worker:
        require(args.stage == 'benchmark' and args.first_workload in WORKLOADS and
                (args.manifest_digest, args.qualification_digest, args.runner_digest) == (digest, qualification_digest, source_digest),
                'Worker requires matching parent evidence')
        path = paths['workers'] / (args.worker + '.json')
        require(paths['workers'].is_dir() and not path.exists(), 'Worker evidence directory invalid or output already exists')
        run_worker(args, ref, digest, qualification_digest, source_digest, path)
    else:
        require(not any((args.first_workload, args.manifest_digest, args.qualification_digest, args.runner_digest)), 'Worker-only arguments')
        if args.stage == 'benchmark':
            benchmark(args, ref, digest, qualification_digest, source_digest, paths)
        else:
            validate_output(args, ref, digest, qualification_digest, source_digest)


if __name__ == '__main__':
    main()