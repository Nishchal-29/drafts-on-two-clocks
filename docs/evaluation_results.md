# Public evaluation results — F.12

This is the project’s measured public evaluation, separate from the organizer’s unchanged [scoring rules](../evaluation.md). All three variants ran three timed replays on each of Burst and Pressure, using the pinned Colab Tesla T4 environment and isolated workers. Default order: optimized → ablation → baseline, with 1.5 s inter-replay cooldown and up to 25 s inter-worker cooldown. Both later waits reached the 25 s limit; GPU temperatures still differed. No claim of a matched-temperature comparison or official hidden score is made.

## Final three-trial medians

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

## Public eligibility and speedups

| Workload | Ablation primary speedup | Optimized primary speedup | F.12 vs ablation (makespan reduction) |
|---|---:|---:|---:|
| Burst (p95 TTFT) | 9.37x | 9.74x | 8.59% |
| Pressure (p95 worst gap) | 5.39x | 5.68x | 7.47% |

- Exactness: 18/18 replays, 216/216 requests. All public latency eligibility checks passed. The optimized public-trace latency score proxy saturates at 20/20 on both traces under the organizer’s formula; it is not a prediction of hidden numerical or overall score.
- Strict historical review: 10/10 checks passed, including the 85 ms absolute Pressure gap goal (72.32 ms), allocated and reserved memory limits. No review exception.
- Verification mechanism: median 12 Burst and 8 Pressure calls in both advanced variants. Eager → graph verification wall time is 460.32 → 330.89 ms (Burst), 364.26 → 231.56 ms (Pressure); same calls, lower measured wall time. Median post-replay temperatures optimized/ablation were 59/65°C (Burst) and 58/66°C (Pressure); system-level differences may also reflect host/GPU conditions.
- Timing and memory: fresh state for each replay, discarded warmups, reset peak allocation after warmup before timing, read peak allocated MiB after each replay. The full 17-arm historical benchmark remains a separate dataset; its medians are not overwritten.

## Evidence

- [Official practice JSON](../results/practice.json) (exact bytes of [clean candidate](../results/f12_practice_clean_20270101T193529682527Z.json)).
- [New isolated diagnostics](../results/f12_submission_isolated_20270101T193529682527Z.json) and [worker files](../results/f12_submission_isolated_20270101T193529682527Z.workers/).
- [Current acceptance receipt](../results/f12_release_acceptance.json), [superseded receipt](../results/f12_release_acceptance_20270101T130556112766Z.json), [historical diagnostics](../results/f12_submission_isolated_20270101T130556112766Z.json).
- [17-arm milestone JSON](../results/final_public_benchmark_20270101T101600257989Z.json) and [CSV](../results/public_milestones.csv).
