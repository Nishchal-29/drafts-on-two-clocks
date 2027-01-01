# Drafts on Two Clocks

Single-GPU FP16 LLM inference engine for **Qwen2.5-1.5B on Tesla T4**. The project balances Burst time-to-first-token and Streaming Pressure inter-token gaps while preserving exact greedy target output. See the [problem statement](problem-statement.pdf) and [evaluation](evaluation.pdf).

## Current release status

**F.12 frozen and accepted for submission.** The unchanged adapter passed the integrated numerical checkpoint (25 workloads, 20 tie targets, 3 fixed trajectories). The updated isolated public benchmark produced 18/18 exact replays (216/216 requests) and passed **all ten** historical timing/memory checks, public eligibility and the absolute 85 ms Pressure gap target. [`results/practice.json`](results/practice.json) is a byte-for-byte copy of the clean measured candidate, bound by the [current release acceptance receipt](results/f12_release_acceptance.json). The earlier acceptance and review-failed measurements remain preserved separately.

### Final public submission measurements (three-trial medians)

| Workload / metric | Baseline | Eager-verify ablation | F.12 optimized |
|---|---:|---:|---:|
| Burst p95 TTFT (ms) | 8010.27 | 855.19 | 822.52 |
| Burst makespan (ms) | 11773.48 | 1744.79 | 1594.84 |
| Burst throughput (tokens/s) | 24.46 | 165.06 | 180.58 |
| Burst peak allocated GPU MiB | 3071.02 | 3700.88 | 3691.19 |
| Pressure p95 TTFT (ms) | 12148.93 | 1476.63 | 1424.72 |
| Pressure p95 worst gap (ms) | 411.07 | 76.22 | 72.32 |
| Pressure makespan (ms) | 13550.21 | 2252.70 | 2084.52 |
| Pressure throughput (tokens/s) | 23.62 | 142.05 | 153.51 |
| Pressure peak allocated GPU MiB | 3080.76 | 3714.36 | 3676.11 |
| Exact request fraction (both workloads) | 1.0 | 1.0 | 1.0 |

F.12 achieves **9.74x Burst TTFT and 5.68x Pressure gap speedups** against the same-run serial baseline. Optimized also beats the eager-verify ablation on all reported latency, throughput and allocated-memory metrics in this run. The verification counters show eager-to-graph wall time falling from 460.32 to 330.89 ms (Burst) and 364.26 to 231.56 ms (Pressure), with identical verification call counts (12 and 8).

The earlier isolated run placed the long baseline worker first and showed hotter optimized trials. The new run uses optimized → ablation → baseline (default seed), and up to 25 s of temperature-aware inter-worker cooldown. The cooldown reached its wait limit before both later workers; temperatures were still unequal, so this fixed-order result is descriptive, not evidence of matched thermal conditions or a universally causal speedup. See [public evaluation results](docs/evaluation_results.md), [new isolated diagnostics](results/f12_submission_isolated_20270101T193529682527Z.json) and [previous diagnostics](results/f12_submission_isolated_20270101T130556112766Z.json). Public performance is not a hidden judge score; the optimized adapter is unchanged.

### Historical milestones (separately measured, not paired comparisons)

| Public median | Serial v0 | D.4.3 | F.12 milestone |
|---|---:|---:|---:|
| Burst p95 TTFT (ms) | 8450.60 | 1162.47 | 882.55 |
| Burst makespan (ms) | 11752.72 | 2199.85 | 1672.74 |
| Pressure p95 TTFT (ms) | 12224.07 | 1924.86 | 1543.03 |
| Pressure p95 worst gap (ms) | 434.90 | 90.60 | 76.74 |
| Pressure makespan (ms) | 13582.59 | 2967.00 | 2221.19 |

Full history: [public milestone CSV](results/public_milestones.csv), [raw 17-arm JSON](results/final_public_benchmark_20270101T101600257989Z.json), [optimization history](docs/optimization_history.md). F.12 does not win every individual metric against F.11; see the measured tradeoffs.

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

These tests can run without torch. GPU graph tests and full replay correctness require the pinned T4 environment. The [technical report draft](output/pdf/f12_technical_report_draft.pdf) reflects the current practice results; the team-written final `report.pdf` and publication of the final release commit remain separate submission deliverables.
