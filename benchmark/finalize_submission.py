"""Finalize or strictly promote measured F.12 public practice evidence.

The explicit, hash-bound TTFT review acceptance applies to one completed run.
Original manifests, numerical checkpoint, diagnostics and worker files are
read-only. No GPU is needed for review, finalize, verify or cleanup.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from benchmark import consolidate, public_submission as frozen, public_submission_isolated as isolated
from phase_e_tools import TRIALS, VARIANTS, WORKLOADS, print_summary, read_json, require, sha256, validate_practice, write_json


ROOT = frozen.ROOT
RESULTS = ROOT / 'results'
QUALIFICATION = RESULTS / 'f12_integration_20270101T115050921962Z.json'
DIAGNOSTICS = RESULTS / 'f12_submission_isolated_20270101T193529682527Z.json'
CANDIDATE = RESULTS / 'f12_practice_clean_20270101T193529682527Z.json'
PRACTICE = RESULTS / 'practice.json'
ACCEPTANCE = RESULTS / 'f12_release_acceptance.json'
PREVIOUS_ACCEPTANCE = RESULTS / 'f12_release_acceptance_20270101T130556112766Z.json'
CLEANUP = RESULTS / 'f12_cleanup_receipt.json'
POLICY = 'f12-explicit-historical-ttft-review-v1'
TTFT_ONLY = {(f, 'p95_ttft_ms') for f in WORKLOADS}


def local_path(path):
    path = Path(path).resolve()
    require(path.is_relative_to(RESULTS.resolve()) and path.is_file(), f'Missing/unsafe result file: {path}')
    return path


def evidence(path):
    path = local_path(path)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha256(path))


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def validate_evidence(qualification, diagnostics, raw_path):
    """Validate both successful strict runs and completed review-failed candidates.

    Do not manufacture a passed diagnostic for the original strict verifier.
    Instead reuse its pinned reference, qualification, isolated worker and raw
    public checks independently, then recompute the original timing review.
    """
    qualification, diagnostics, raw_path = map(local_path, (qualification, diagnostics, raw_path))
    require(len({qualification, diagnostics, raw_path}) == 3, 'Evidence paths must be distinct')
    ref, digest = frozen.verified_reference()
    q_digest = sha256(qualification)
    q = frozen.validate_qualification(qualification, ref, digest)
    source_digest = isolated.runner_digest()
    diag_digest = sha256(diagnostics)
    d = read_json(diagnostics)
    require(d['complete'] is True and d['stage'] == 'benchmark' and d['mode'] == isolated.MODE and
            d['manifest_sha256'] == digest and d['qualification_sha256'] == q_digest and
            d['runner_sha256'] == source_digest and d['environment'] == ref['environment'],
            'Incomplete or stale isolated evidence')
    require(d['exact_replays'] == len(WORKLOADS)*len(VARIANTS)*TRIALS and
            set(d['canary']) == set(VARIANTS) and all(x is True for x in d['canary'].values()),
            'Missing public exactness/canary evidence')
    settings = d['settings']
    require(settings['trials'] == TRIALS and settings['optimized'] == frozen.OPTIMIZED and
            settings['ablation'] == frozen.ABLATION and settings['optimized_options'] == dict(frozen.OPTIONS) and
            settings['input_sha256'] == sha256(frozen.INPUTS) and settings['canary_sha256'] == sha256(frozen.CANARY) and
            settings['workers_per_variant'] == settings['warmups_per_workload'] == 1 and
            1.5 <= settings['cooldown_s'] <= 10, 'Isolated benchmark settings differ')
    oracle = {f: ref['cases'][f]['expected'] for f in WORKLOADS}
    require(d['oracle_token_ids'] == oracle and set(d['workloads']) == set(WORKLOADS), 'Public oracle/workloads differ')
    require(d['worker_order'] == isolated.worker_order(settings['seed']) and
            [w['variant'] for w in d['workers']] == d['worker_order'] and
            len({w['pid'] for w in d['workers']}) == len(VARIANTS), 'Worker order/identity mismatch')
    raw_digest = sha256(raw_path)
    require(d['practice_sha256'] == raw_digest, 'Raw public data hash mismatch')
    raw = read_json(raw_path)
    require(raw['environment'] == ref['environment'], 'Raw environment differs')
    summary = validate_practice(raw, read_json(frozen.INPUTS), read_json(frozen.CANARY), oracle)
    require(summary == d['summary'], 'Summary differs from raw public trials')
    workers = []
    for index, item in enumerate(d['workers']):
        variant = item['variant']
        path = local_path(isolated.paths_for(diagnostics)['workers'] / (variant + '.json'))
        require(item['file'] == path.relative_to(diagnostics.parent).as_posix() and item['sha256'] == sha256(path) and
                item['returncode'] == 0, 'Changed/missing worker evidence')
        worker = read_json(path)
        first = WORKLOADS[index % len(WORKLOADS)]
        isolated.validate_worker(worker, ref, variant, first, digest, q_digest, source_digest, settings['cooldown_s'])
        require(item['first_workload'] == first and item['pid'] == worker['pid'] and
                item['owner_final'] == worker['owner_final'] and d['canary'][variant] == worker['canary']['exact'],
                'Worker metadata differs')
        for f in WORKLOADS:
            require(set(d['workloads'][f]) == set(VARIANTS) and d['workloads'][f][variant] == worker['trials'][f] and
                    raw['workloads'][f][variant]['trials'] == [x['result'] for x in worker['trials'][f]],
                    'Public raw/diagnostic/worker trials disagree')
        workers.append(dict(variant=variant, **evidence(path)))
    review = frozen.timing_review(summary, ref, d['workloads'])
    require(review == d['timing_review'] and d['release_ready'] is review['passed'], 'Original review state disagrees')
    require(sha256(diagnostics) == diag_digest and sha256(qualification) == q_digest and sha256(raw_path) == raw_digest,
            'Evidence changed while validating')
    return dict(ref=ref, manifest_sha256=digest, runner_sha256=source_digest,
                qualification=evidence(qualification), diagnostics=evidence(diagnostics), raw=evidence(raw_path), workers=workers,
                summary=summary, review=review, original_release_ready=d['release_ready'], exact_replays=d['exact_replays'],
                numerical=dict(workloads=len(q['workloads']), ties=len(q['ties']), fixed=len(q['fixed'])),
                exact_requests=sum(len(row['result']['token_ids']) for groups in d['workloads'].values()
                                   for trials in groups.values() for row in trials))


def public_and_hard_limits(result):
    # The organizer's eligibility comparison uses the actual measured baseline.
    # Retain the project's additional VRAM and absolute Pressure gap constraints.
    require(all(row['exact_request_fraction'] == 1. and row['latency_eligible'] for row in result['summary']),
            'Public exactness or latency eligibility failed')
    hard = [c for c in result['review']['checks'] if c['metric'] in ('peak_allocated_mib', 'peak_reserved_mib', 'pressure_gap_goal')]
    require(len(hard) == 5 and all(c['passed'] for c in hard), 'Hard VRAM or absolute Pressure gap limit failed')
    return hard


def review_exception(result, approval=None, reason=None):
    public_and_hard_limits(result)
    failed = [c for c in result['review']['checks'] if not c['passed']]
    if not failed:
        require(approval is None and reason is None, 'Strict review passed; no exception is necessary')
        return []
    require(all((c['workload'], c['metric']) in TTFT_ONLY for c in failed),
            'Only historical TTFT deviations are eligible for explicit review; no other failed gate may be waived')
    reviewed = []
    for c in failed:
        band = result['ref']['prior_aa'][f"{c['workload']}:{c['metric']}"]['band_ms']
        overage = c['current'] - c['review_limit']
        require(0 < overage <= band and c['current'] < c['d43'],
                'TTFT deviation too large for this limited exception or no improvement over historical D.4.3')
        reviewed.append(dict(**c, exceeded_by_ms=overage, historical_aa_band_ms=band))
    require(approval == result['diagnostics']['sha256'] and isinstance(reason, str) and bool(reason.strip()),
            'Explicit acceptance requires --accept-ttft-review with the exact diagnostics SHA-256 and --reason')
    return reviewed


def make_receipt(result, approval, reason, created, supersedes=None):
    deviations = review_exception(result, approval, reason)
    receipt = dict(schema=POLICY, created_utc=created, accepted=True, publication='final-f12-public-practice',
                finalizer_sha256=sha256(Path(__file__)), manifest_sha256=result['manifest_sha256'],
                runner_sha256=result['runner_sha256'], qualification=result['qualification'], diagnostics=result['diagnostics'],
                source_candidate=result['raw'], workers=result['workers'], practice_sha256=result['raw']['sha256'],
                optimized=frozen.OPTIMIZED, ablation=frozen.ABLATION, numerical=result['numerical'],
                exact_replays=result['exact_replays'], exact_requests=result['exact_requests'], public_eligible=True,
                hard_limits_passed=True, original_release_ready=result['original_release_ready'],
                original_timing_review=result['review'], historical_review_passed=result['review']['passed'],
                accepted_ttft_deviations=deviations, approval=dict(diagnostics_sha256=approval, reason=reason),
                summary=result['summary'], note='Original historical review retained unchanged; acceptance is scoped to these exact evidence bytes. Public proxy is not a hidden judge score.')
    if supersedes is not None:
        require(not deviations and result['review']['passed'], 'A promotion must pass the strict review')
        receipt['supersedes'] = supersedes
    return receipt


def publish_bytes(source, target, expected_digest, *, allow_current=None):
    """Publish exact validated bytes; never overwrite an unexpected file."""
    source, target = Path(source).resolve(), Path(target).resolve()
    require(target.is_relative_to(RESULTS.resolve()) and source != target, 'Unsafe publication path')
    require(sha256(source) == expected_digest, 'Source changed before publication')
    if target.exists():
        current = sha256(target)
        if current == expected_digest:
            return
        require(allow_current is not None and current == allow_current, 'Refusing to replace unexpected existing practice data')
    else:
        current = None
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.finalize.tmp')
    with tmp.open('xb') as handle:
        handle.write(source.read_bytes())
    try:
        require(sha256(tmp) == expected_digest and (sha256(target) if target.exists() else None) == current,
                'Publication source or target changed during copy')
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()


def verify_previous_acceptance(path=PREVIOUS_ACCEPTANCE):
    """Check the prior receipt against the immutable cleanup anchor and its evidence.

    The prior runner and finalizer have since changed; do not reinterpret its
    old failed review with the current runner or rewrite any historical bytes.
    """
    prior = read_json(path)
    cleanup = read_json(CLEANUP)
    require(cleanup['complete'] is True and sha256(path) == cleanup['acceptance_sha256'] and
            prior['accepted'] is True and prior['manifest_sha256'] == cleanup['manifest_sha256'],
            'Previous acceptance does not match the cleanup anchor')
    for item in (prior['qualification'], prior['diagnostics'], prior['source_candidate'], *prior['workers']):
        require(evidence(ROOT/item['path'])['sha256'] == item['sha256'], 'Previous acceptance evidence changed: '+item['path'])
    require(prior['practice_sha256'] == prior['source_candidate']['sha256'], 'Previous practice hash mismatch')
    return prior


def verify_receipt():
    receipt = read_json(ACCEPTANCE)
    result = validate_evidence(ROOT/receipt['qualification']['path'], ROOT/receipt['diagnostics']['path'], ROOT/receipt['source_candidate']['path'])
    supersedes = receipt.get('supersedes')
    if supersedes is not None:
        verify_previous_acceptance()
        require(supersedes == evidence(PREVIOUS_ACCEPTANCE), 'Superseded receipt hash/path mismatch')
    expected = make_receipt(result, receipt['approval']['diagnostics_sha256'], receipt['approval']['reason'], receipt['created_utc'], supersedes)
    require(receipt == expected and sha256(PRACTICE) == receipt['practice_sha256'], 'Acceptance receipt or official practice changed')
    return receipt


def finalize(qualification, diagnostics, raw, approval, reason):
    if ACCEPTANCE.exists():
        receipt = verify_receipt()
        require(receipt['diagnostics'] == evidence(diagnostics) and receipt['qualification'] == evidence(qualification) and
                receipt['source_candidate'] == evidence(raw), 'Existing acceptance belongs to a different run')
        return receipt
    result = validate_evidence(qualification, diagnostics, raw)
    receipt = make_receipt(result, approval, reason, datetime.now(timezone.utc).isoformat())
    historical = read_json(ROOT/'archive/pre_f12_freeze_manifest.json')['files']['results/practice.json']
    publish_bytes(raw, PRACTICE, receipt['practice_sha256'], allow_current=historical)
    require(not ACCEPTANCE.exists(), 'Acceptance already exists')
    write_json(ACCEPTANCE, receipt)
    return verify_receipt()


def promote(qualification, diagnostics, raw):
    """Replace the original acceptance with a strictly passing fresh run.

    Preserve the previous acceptance byte-for-byte; the cleanup receipt still
    binds that original decision. No threshold exceptions or timing edits.
    """
    result = validate_evidence(qualification, diagnostics, raw)
    require(result['original_release_ready'] and result['review']['passed'], 'Promotion requires a strictly passing run')
    public_and_hard_limits(result)
    current = read_json(ACCEPTANCE)
    if current.get('supersedes') is not None:
        receipt = verify_receipt()
        require(receipt['diagnostics'] == result['diagnostics'] and receipt['source_candidate'] == result['raw'],
                'Existing promotion belongs to another run')
        return receipt
    prior = verify_previous_acceptance(ACCEPTANCE)
    old_digest = sha256(ACCEPTANCE)
    require(sha256(PRACTICE) == prior['practice_sha256'], 'Existing practice does not match previous acceptance')
    require(prior['manifest_sha256'] == result['manifest_sha256'] and prior['qualification'] == result['qualification'],
            'Promotion must retain the frozen adapter and numerical checkpoint')
    publish_bytes(ACCEPTANCE, PREVIOUS_ACCEPTANCE, old_digest)
    receipt = make_receipt(result, None, None, datetime.now(timezone.utc).isoformat(), evidence(PREVIOUS_ACCEPTANCE))
    require(sha256(ACCEPTANCE) == old_digest, 'Previous acceptance changed before publication')
    publish_bytes(raw, PRACTICE, receipt['practice_sha256'], allow_current=prior['practice_sha256'])
    try:
        write_json(ACCEPTANCE, receipt)
        verified = verify_receipt()
        verify_cleanup(verified)
        return verified
    except BaseException:
        # Restore the original bytes if the new receipt or archive verification fails.
        publish_bytes(ROOT/prior['source_candidate']['path'], PRACTICE, prior['practice_sha256'], allow_current=receipt['practice_sha256'])
        if sha256(ACCEPTANCE) != old_digest:
            publish_bytes(PREVIOUS_ACCEPTANCE, ACCEPTANCE, old_digest, allow_current=sha256(ACCEPTANCE))
        raise


def cleanup_plan():
    data = consolidate.plan()
    snapshot = read_json(ROOT/'archive/pre_f12_freeze_manifest.json')['files']
    # Historical measurement-control test imports a historical proof test and
    # probe runner; move it rather than leave an uncollectable active test.
    name = 'tests/test_f5s_benchmark.py'
    if (ROOT/name).exists():
        require(sha256(ROOT/name) == snapshot[name], f'Changed historical test: {name}')
        data['moves'].append(dict(source=name, destination='archive/historical/tests/test_f5s_benchmark.py', sha256=snapshot[name]))
    moving = {r['source'] for r in data['moves']}
    entries = ['benchmark/finalize_submission.py', 'benchmark/public_submission_isolated.py', *consolidate.ENTRYPOINTS]
    entries.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('test_*.py') if p.relative_to(ROOT).as_posix() not in moving)
    active = consolidate.local_dependencies(entries)
    require(not (moving & active), f'Archive would remove active dependencies: {sorted(moving & active)}')
    data['protected_python'] = sorted(active)
    return data


def verify_cleanup(receipt):
    data = read_json(CLEANUP)
    acceptance_digest = sha256(ACCEPTANCE)
    if receipt.get('supersedes') is not None:
        verify_previous_acceptance()
        require(receipt['supersedes'] == evidence(PREVIOUS_ACCEPTANCE), 'Cleanup superseded receipt mismatch')
        acceptance_digest = receipt['supersedes']['sha256']
    require(data['complete'] is True and data['acceptance_sha256'] == acceptance_digest and
            data['manifest_sha256'] == receipt['manifest_sha256'], 'Cleanup receipt does not match accepted release')
    for row in data['moves']:
        src, dest = (ROOT/row['source']).resolve(), (ROOT/row['destination']).resolve()
        require(src.is_relative_to(ROOT) and dest.is_relative_to(ROOT) and not src.exists() and
                dest.is_file() and sha256(dest) == row['sha256'], 'Archived file missing, changed or restored: '+row['source'])
    frozen.verified_reference()
    return data


def cleanup(apply=False):
    receipt = verify_receipt()
    if CLEANUP.exists():
        data = verify_cleanup(receipt)
        print('Cleanup already completed:', len(data['moves']), 'files', flush=True)
        return data
    data = cleanup_plan()
    print('Proposed moves:', len(data['moves']), '; retained experiment dependencies:', len(data['blocked']), flush=True)
    if not apply:
        for row in data['moves']:
            print(row['source'], '->', row['destination'])
        return data
    # Verify the original ZIP before moving anything, then preflight every
    # individual file and its exact hash. No recursive move/delete is used.
    archive = read_json(ROOT/'archive/pre_f12_freeze_manifest.json')
    require(sha256(ROOT/'archive/pre_f12_freeze.zip') == archive['sha256'], 'Historical snapshot changed')
    moves = []
    for row in data['moves']:
        src, dest = (ROOT/row['source']).resolve(), (ROOT/row['destination']).resolve()
        require(src.is_relative_to(ROOT) and dest.is_relative_to(ROOT) and src.is_file() and not dest.exists() and
                row['sha256'] == archive['files'][row['source']] == sha256(src), 'Unsafe or changed archive move: '+row['source'])
        moves.append((src, dest, row['sha256']))
    require(len({s for s, _, _ in moves}) == len(moves) == len({d for _, d, _ in moves}) and
            not ({s for s, _, _ in moves} & {d for _, d, _ in moves}), 'Conflicting archive paths')
    done = []
    try:
        for src, dest, digest in moves:
            require(src.is_file() and sha256(src) == digest and not dest.exists(), 'Archive source changed after preflight')
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            done.append((src, dest, digest))
        frozen.verified_reference()
        require(all(not src.exists() and sha256(dest) == digest for src, dest, digest in done), 'Archive move verification failed')
        data.update(complete=True, acceptance_sha256=sha256(ACCEPTANCE), manifest_sha256=receipt['manifest_sha256'],
                    note='Non-destructive archive after explicit release acceptance; original snapshot retained.')
        write_json(CLEANUP, data)
    except BaseException:
        # Roll back only the exact files moved by this operation.
        for src, dest, digest in reversed(done):
            require(not src.exists() and dest.is_file() and sha256(dest) == digest, 'Rollback blocked; original snapshot remains available')
            dest.rename(src)
        raise
    print('Cleanup complete:', len(done), 'files archived; frozen manifest verified.', flush=True)
    return verify_cleanup(receipt)


def reproduce(qualification, out):
    """Fresh T4 reproduction in a separate checkout; never rewrite the receipt.

    Cross-session historical timings are descriptive for a reproduced public
    comparison. The accepted frozen metrics remain in their candidate/receipt.
    A new run must pass public eligibility, exactness, worker/graph validation,
    memory and absolute gap checks to write the requested raw output.
    """
    out = out.resolve()
    require(out.is_relative_to(RESULTS.resolve()), 'Reproduction output must be under results/')
    require(not out.exists() or out == PRACTICE.resolve(), 'Use a fresh reproduction output path')
    receipt = verify_receipt() if out == PRACTICE.resolve() and PRACTICE.exists() else None
    tag = stamp()
    diagnostics = RESULTS/f'f12_submission_reproduction_{tag}.json'
    raw = RESULTS/f'f12_submission_reproduction_{tag}.raw.json'
    subprocess.run([sys.executable, '-u', '-m', 'benchmark.public_submission_isolated', '--stage', 'benchmark',
                    '--qualification', str(qualification), '--diagnostics', str(diagnostics), '--out', str(raw)], cwd=ROOT, check=True)
    if not raw.exists():
        raw = isolated.paths_for(diagnostics)['candidate']
    result = validate_evidence(qualification, diagnostics, raw)
    public_and_hard_limits(result)
    publish_bytes(raw, out, result['raw']['sha256'], allow_current=receipt['practice_sha256'] if receipt else None)
    print('REPRODUCED public practice:', out, '; original frozen acceptance and candidate unchanged.', flush=True)
    print('Historical timing review passed:', result['review']['passed'], '; fresh evidence:', diagnostics, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('review', 'finalize', 'promote', 'verify', 'cleanup', 'reproduce'), default='review')
    p.add_argument('--qualification', type=Path, default=QUALIFICATION)
    p.add_argument('--diagnostics', type=Path, default=DIAGNOSTICS)
    p.add_argument('--candidate', type=Path)
    p.add_argument('--accept-ttft-review', metavar='DIAGNOSTICS_SHA256')
    p.add_argument('--reason')
    p.add_argument('--apply', action='store_true', help='Actually apply cleanup rather than print preview')
    p.add_argument('--out', type=Path, default=PRACTICE, help='Only for reproduction; use a separate checkout for practice.json')
    a = p.parse_args(argv)
    require(not a.apply or a.stage == 'cleanup', '--apply is only for cleanup')
    if a.stage == 'verify':
        receipt = verify_receipt()
        if CLEANUP.exists(): verify_cleanup(receipt)
        print('F.12 accepted release verified:', receipt['practice_sha256'], '; historical review passed:', receipt['historical_review_passed'])
    elif a.stage == 'cleanup':
        cleanup(a.apply)
    elif a.stage == 'reproduce':
        reproduce(a.qualification.resolve(), a.out.resolve())
    else:
        default_raw = CANDIDATE if a.diagnostics.resolve() == DIAGNOSTICS.resolve() else isolated.paths_for(a.diagnostics)['candidate']
        raw = (a.candidate or default_raw).resolve()
        if a.stage == 'review':
            result = validate_evidence(a.qualification, a.diagnostics, raw)
            public_and_hard_limits(result)
            print_summary(result['summary'])
            print('Diagnostics SHA-256:', result['diagnostics']['sha256'])
            print('Original timing review:', json.dumps(result['review'], indent=2))
        elif a.stage == 'promote':
            require(a.accept_ttft_review is None and a.reason is None, 'Promotion does not allow review exceptions')
            receipt = promote(a.qualification, a.diagnostics, raw)
            print('F.12 STRICT PROMOTION:', PRACTICE, '; historical review passed:', receipt['historical_review_passed'])
        else:
            receipt = finalize(a.qualification, a.diagnostics, raw, a.accept_ttft_review, a.reason)
            print('F.12 ACCEPTED:', PRACTICE, '; historical review passed:', receipt['historical_review_passed'])


if __name__ == '__main__':
    main()
