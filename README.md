# Drafts on Two Clocks

Single-GPU FP16 LLM inference engine for **Qwen2.5-1.5B on Tesla T4**. The project balances Burst time-to-first-token and Streaming Pressure inter-token gaps while preserving exact greedy target output. See the [problem statement](problem-statement.pdf) and [evaluation](evaluation.pdf).

## Current release status

**F.12 frozen and accepted for submission.** The frozen adapter passed the integrated numerical checkpoint (25 workloads, 20 tie targets, 3 fixed trajectories), and the isolated public benchmark produced 18/18 exact replays (216/216 requests). The actual measured raw output is now [`results/practice.json`](results/practice.json). The original cross-session historical review remains failed on two small TTFT deviations (7.09 ms Burst, 9.21 ms Pressure); the other eight checks, public eligibility, VRAM limits and absolute 85 ms Pressure gap target passed. A separate, explicit, hash-bound [release acceptance receipt](results/f12_release_acceptance.json) records that decision without editing benchmark measurements or flags.

### Final public submission measurements (three-trial medians)

| Workload / metric | Baseline | Eager-verify ablation | F.12 optimized |
|---|---:|---:|---:|
| Burst p95 TTFT (ms) | 8340.11 | 860.51 | 933.77 |
| Burst makespan (ms) | 11768.94 | 1775.17 | 1750.83 |
| Burst throughput (tokens/s) | 24.47 | 162.24 | 164.49 |
| Burst peak allocated GPU MiB | 3071.02 | 3700.88 | 3691.19 |
| Pressure p95 TTFT (ms) | 12502.60 | 1473.86 | 1629.40 |
| Pressure p95 worst gap (ms) | 408.53 | 79.95 | 80.33 |
| Pressure makespan (ms) | 14089.18 | 2270.89 | 2317.37 |
| Pressure throughput (tokens/s) | 22.71 | 140.91 | 138.09 |
| Pressure peak allocated GPU MiB | 3080.76 | 3714.36 | 3676.11 |
| Exact request fraction (both workloads) | 1.0 | 1.0 | 1.0 |

F.12 achieves 8.93x Burst TTFT and 5.09x Pressure gap speedups against the same-run serial baseline. The first integrated, interleaved benchmark showed graphed verification improve makespan against the ablation on both workloads. In the final isolated benchmark, the optimized variant ran after the long baseline worker and at higher measured GPU temperatures, so the ablation wins some end-to-end metrics. The dispatch counters still show verification time falling from 493.13 to 355.96 ms (Burst) and 370.14 to 248.53 ms (Pressure). This is evidence for the mechanism, not proof that F.12 beats the ablation on every trace under matched conditions. See the [final isolated diagnostics](results/f12_submission_isolated_20270101T130556112766Z.json) and its worker files. Public performance is not a hidden judge score; the optimized adapter is unchanged.

### Historical milestones (separately measured, not paired comparisons)

| Public median | Serial v0 | D.4.3 | F.12 milestone |
|---|---:|---:|---:|
| Burst p95 TTFT (ms) | 8450.60 | 1162.47 | 882.55 |
| Burst makespan (ms) | 11752.72 | 2199.85 | 1672.74 |
| Pressure p95 TTFT (ms) | 12224.07 | 1924.86 | 1543.03 |
| Pressure p95 worst gap (ms) | 434.90 | 90.60 | 76.74 |
| Pressure makespan (ms) | 13582.59 | 2967.00 | 2221.19 |

Full history: [public milestone CSV](results/public_milestones.csv), [raw 17-arm JSON](results/final_public_benchmark_20270101T101600257989Z.json), [optimization history](docs/optimization_history.md), [freeze plan](f12_freeze_cleanup_plan.md). F.12 does not win every individual metric against F.11; see the measured tradeoffs.

## Public practice (pinned Colab T4)

Use [submission_benchmark.ipynb](submission_benchmark.ipynb) (default `STAGE='verify'`) for offline verification of the accepted result. To rerun the measured comparison on a pinned Colab T4 in a separate checkout, run from the repository root:

```bash
python benchmark/setup_t4.py
python -m benchmark.finalize_submission --stage reproduce
```

The reproduction command validates the existing numerical checkpoint without regenerating oracles; performs **18 timed public replays** in three isolated workers after discarded warmups; then writes the newly measured `results/practice.json` only after exactness, public eligibility, graph/worker validation, memory and absolute gap checks. It preserves the original accepted candidate, receipt and diagnostic files; historical timing review is reported separately for the reproduction. Use a separate checkout to avoid changing the frozen committed raw result, or add `--out results/reproduced_practice.json` for a non-overwriting local comparison. See [reproducibility](docs/reproducibility.md) for finalization and validation.

CPU-only verification of the accepted release and archived files:

```bash
python -m benchmark.finalize_submission --stage verify
```

## Judge adapter

`submission.make_engine(context, variant)` supports exactly:

- `optimized`: `phase-f12-complete` (24 prefill + 30 exact verify + 3 folded ordinary Q1 captures, besides original Q1).
- `ablation`: `phase-f12-eager-verify`, only the exact verification graph replay disabled; same scheduler/guard/prefill/folded Q1 and graph residency.

Fresh request, prefix and KV state on each call; reusable compiled graph bank outside timed steps. Release runtime never reads fixtures, archived oracle outputs or results. Unsupported shapes follow qualified fallbacks. See [architecture](docs/architecture.md) for code entry points and invariants.

## Reproduce development milestones / review archive

`final_benchmark.ipynb` displays existing results by default. All 17 configurations are retained in `benchmark/milestones.py`. To reproduce the original historical benchmark in its exact source layout:

```bash
python -m benchmark.public_milestones --verify-only
python -m benchmark.public_milestones --out results/milestones_replay.json
```

The [archive](archive/README.md) preserves the entire pre-freeze source and evidence chain. The [cleanup receipt](results/f12_cleanup_receipt.json) records 148 non-destructive moves: experiments under `archive/experiments/`, older proof scripts/tests under `archive/historical/`, milestone notebooks under `notebooks/milestones/`, and historical qualification results under `results/qualification/`. Files still imported by the release or the retained milestone implementations remain active. Use the original-layout snapshot for runnable historical notebooks and proof scripts. No research evidence is deleted.

## Tests

```bash
python -m unittest -v tests.test_frozen_f12 tests.test_phase_e tests.test_final_benchmark tests.test_public_submission_isolated tests.test_finalize_submission
```

These tests can run without torch. GPU graph tests and full replay correctness require the pinned T4 environment. The team-written `report.pdf` and publication of the final release commit remain separate submission deliverables.
