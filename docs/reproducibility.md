# Reproducibility and final release

## Final F.12 evidence (offline)

`results/practice.json` is the exact measured bytes of `results/f12_practice_clean_20270101T193529682527Z.json`. The corresponding `results/f12_submission_isolated_20270101T193529682527Z.json` records `release_ready: true` and all ten timing/memory checks passed. The original numerical checkpoint, three isolated worker files, raw trial tokens/timestamps, memory/public eligibility checks and strict historical review were revalidated offline. The [new acceptance](../results/f12_release_acceptance.json) binds their hashes; no exception is required. The [prior acceptance](../results/f12_release_acceptance_20270101T130556112766Z.json) and its raw/diagnostic evidence are unchanged, including the earlier review's two TTFT failures. The original cleanup receipt continues to bind the earlier acceptance by hash.

```bash
python -m benchmark.finalize_submission --stage verify
```

This CPU-only command verifies the frozen source manifest, the 25-case numerical checkpoint (+20 tie targets, 3 fixed trajectories), exact per-worker and raw trial evidence, strict timing review, both acceptance receipts and 148 archived file hashes. No CUDA model is loaded. `submission_benchmark.ipynb` defaults to the same offline verify operation.

## Reproduce the public practice on T4

In a separate checkout of the accepted revision, select a Tesla T4 and run:

```bash
python benchmark/setup_t4.py
python -m benchmark.finalize_submission --stage reproduce
```

This uses the pinned integration checkpoint `results/f12_integration_20270101T115050921962Z.json` without rebuilding serial oracles. The CPU parent launches three sequential, independent worker processes in seeded order with baseline last (default seed: optimized → ablation → baseline). The parent waits up to 25 s between workers for GPU temperature to approach the first worker’s initial reading; actual wait and telemetry are recorded. This is not a guarantee of equal temperatures. Each loads the target model once; baseline never owns a F.12 bank and each advanced variant retains one 57-graph bank. A canary and one discarded full replay per workload precede exactly three timed trials per workload. The public driver supplies its short warmups and fresh measured engines. GPU telemetry is recorded outside the timed replay; each worker records graph generation and inventory. Only 18 timed trials enter raw practice output.

The command creates new timestamped diagnostic and worker evidence under `results/` and a fresh measured raw file, then validates exactness, worker identity, public eligibility, VRAM and the absolute Pressure gap constraints before writing `results/practice.json`. It reports the historical comparison separately and does not rewrite the accepted submission receipt/candidate, so the offline accepted-release verifier intentionally detects a different official raw file in a reproduction checkout. Do not commit that checkout's reproducible raw output over the accepted result without a new release decision. Use `--out results/reproduced_practice.json` to keep the accepted official file unchanged; choose a fresh `--out` for every reproduction. No rerun was needed to finalize the existing candidate.

If the numerical checkpoint is lost, recover the original file first. If necessary, the unchanged `python -m benchmark.public_submission --stage numerical --qualification results/f12_integration_fresh.json` performs the integrated numerical gate in a separate process; pass that checkpoint with `--qualification` to the reproduction command. Do not change source hashes in the freeze manifest.

## Promote the strict clean candidate (offline)

For a checkout still containing the previously accepted practice and the updated runner plus new evidence, the following explicitly checks and promotes the clean run:

```bash
python -m benchmark.finalize_submission --stage review
python -m benchmark.finalize_submission --stage promote
python -m benchmark.finalize_submission --stage verify
```

The default review/promotion arguments point to the new diagnostic and clean candidate. Promotion requires all original strict gates, the same numerical checkpoint and frozen manifest; it rejects review exceptions, stale runner hashes and unexpected existing practice bytes. It copies the original acceptance byte-for-byte to its timestamped historical path (anchored by the unchanged cleanup receipt), then publishes the new raw bytes and acceptance. Repeat promotion of the same run is idempotent. The earlier failed review is historical evidence, not a changed threshold. The historical original-layout archive remains the reproducible source for earlier experiment runners.

## Reproduce historical development milestones

The snapshot `archive/pre_f12_freeze.zip` contains the original source layout, tests, raw results and D.4.3 practice output. `archive/pre_f12_freeze_manifest.json` binds all original file hashes. The 17-variant public benchmark remains in `results/final_public_benchmark_20270101T101600257989Z.json` with its CSV summary. The active milestone registry is `benchmark/milestones.py`.

```bash
python -m benchmark.public_milestones --verify-only
python -m benchmark.public_milestones --out results/milestones_replay.json
```

The second command extracts the verified original source into a temporary directory and executes its exact old 17-arm benchmark (three trials per public workload). Usually just read `results/public_milestones.csv` or run `final_benchmark.ipynb` with `RERUN=False`. Historical notebooks in `notebooks/milestones/`, experiments under `archive/experiments/`, and historical proof scripts/tests under `archive/historical/` are for inspection; reproduce them from the original-layout snapshot rather than running their moved paths directly.

`results/f12_cleanup_receipt.json` lists all 148 files moved with hashes. Seven rejected-experiment-named dependencies were intentionally retained because active implementations or tests import them. A historical F.5S measurement-control test was moved alongside its historical proof test to avoid a broken active import. The release runtime does not read any result, reference, or archive file. The immutable freeze manifest continues to describe the pre-release integration checkpoint; current publication status is recorded by the new acceptance receipt, which references the superseded receipt. The cleanup receipt remains bound to the original acceptance.
