# Reproducibility and final release

## Final F.12 evidence (offline)

`results/practice.json` now contains the exact bytes of `results/f12_submission_isolated_20270101T130556112766Z.practice_candidate.json`. The 18 measured public replays, three worker files and numerical checkpoint were independently revalidated. The original diagnostic still has `release_ready: false`: its 5% cross-session TTFT review missed by 7.09 ms (Burst) and 9.21 ms (Pressure). The separate `results/f12_release_acceptance.json` records explicit acceptance of those two deviations for that exact diagnostic SHA-256, not a change to the old thresholds. All other review checks, public eligibility, VRAM, exactness and the absolute Pressure gap target passed.

```bash
python -m benchmark.finalize_submission --stage verify
```

This CPU-only command verifies the frozen source manifest, the 25-case numerical checkpoint (+20 tie targets, 3 fixed trajectories), exact per-worker and raw trial evidence, the original timing review, explicit acceptance and 148 archived file hashes. No CUDA model is loaded. `submission_benchmark.ipynb` defaults to the same offline verify operation. The original acceptance and raw candidate remain immutable.

## Reproduce the public practice on T4

In a separate checkout of the accepted revision, select a Tesla T4 and run:

```bash
python benchmark/setup_t4.py
python -m benchmark.finalize_submission --stage reproduce
```

This uses the pinned integration checkpoint `results/f12_integration_20270101T115050921962Z.json` without rebuilding serial oracles. The CPU parent launches three sequential, independent worker processes in seeded order. Each loads the target model once; baseline never owns a F.12 bank and each advanced variant retains one 57-graph bank. A canary and one discarded full replay per workload precede exactly three timed trials per workload. The public driver supplies its short warmups and fresh measured engines. GPU telemetry is recorded outside the timed replay; each worker records graph generation and inventory. Only 18 timed trials enter raw practice output.

The command creates new timestamped diagnostic and worker evidence under `results/` and a fresh measured raw file, then validates exactness, worker identity, public eligibility, VRAM and the absolute Pressure gap constraints before writing `results/practice.json`. It reports the historical comparison separately and does not rewrite the accepted submission receipt/candidate, so the offline accepted-release verifier intentionally detects a different official raw file in a reproduction checkout. Do not commit that checkout's reproducible raw output over the accepted result without a new release decision. Use `--out results/reproduced_practice.json` to keep the accepted official file unchanged; choose a fresh `--out` for every reproduction. No rerun was needed to finalize the existing candidate.

If the numerical checkpoint is lost, recover the original file first. If necessary, the unchanged `python -m benchmark.public_submission --stage numerical --qualification results/f12_integration_fresh.json` performs the integrated numerical gate in a separate process; pass that checkpoint with `--qualification` to the reproduction command. Do not change source hashes in the freeze manifest.

## Finalize on an unmodified copy of the previous workspace

For a copy of the workspace that still has the pre-freeze `results/practice.json`, the accepted run can be reviewed and published without a GPU:

```bash
python -m benchmark.finalize_submission --stage review
python -m benchmark.finalize_submission --stage finalize --accept-ttft-review 5dfc8082f25f9f6d928ea5c3626b0225b8a30a38247d817e477ba6313a19ef0c --reason "Explicit acceptance of this run's two reviewed historical TTFT deviations; exactness, memory, public eligibility and absolute gap passed."
python -m benchmark.finalize_submission --stage cleanup
python -m benchmark.finalize_submission --stage cleanup --apply
python -m benchmark.finalize_submission --stage verify
```

Only use the approval flag for the identified diagnostic bytes after reviewing the failures: the tool refuses any unrelated failed check, any unknown output replacement, or a TTFT overage larger than its historical A/A band. Publication copies the exact measured bytes, never generates replacement timestamps. Cleanup dry-runs by default, verifies every source and destination, then moves individual files; it never deletes experiment evidence. The already-completed local release is idempotently verified instead of reapplying the moves. The original `benchmark.consolidate` strict validation path remains available for runs with an actual passed original timing review.

## Reproduce historical development milestones

The snapshot `archive/pre_f12_freeze.zip` contains the original source layout, tests, raw results and D.4.3 practice output. `archive/pre_f12_freeze_manifest.json` binds all original file hashes. The 17-variant public benchmark remains in `results/final_public_benchmark_20270101T101600257989Z.json` with its CSV summary. The active milestone registry is `benchmark/milestones.py`.

```bash
python -m benchmark.public_milestones --verify-only
python -m benchmark.public_milestones --out results/milestones_replay.json
```

The second command extracts the verified original source into a temporary directory and executes its exact old 17-arm benchmark (three trials per public workload). Usually just read `results/public_milestones.csv` or run `final_benchmark.ipynb` with `RERUN=False`. Historical notebooks in `notebooks/milestones/`, experiments under `archive/experiments/`, and historical proof scripts/tests under `archive/historical/` are for inspection; reproduce them from the original-layout snapshot rather than running their moved paths directly.

`results/f12_cleanup_receipt.json` lists all 148 files moved with hashes. Seven rejected-experiment-named dependencies were intentionally retained because active implementations or tests import them. A historical F.5S measurement-control test was moved alongside its historical proof test to avoid a broken active import. The release runtime does not read any result, reference, or archive file. The immutable freeze manifest continues to describe the pre-release integration checkpoint; final publication status is recorded by the separate acceptance and cleanup receipts.
