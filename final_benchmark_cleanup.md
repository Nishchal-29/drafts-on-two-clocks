# Final public benchmark and cleanup review (before F.12 freeze)

## Decision and benchmark scope

Stop adding inference optimizations. Run final_benchmark.ipynb on the pinned
T4 before any cleanup or adapter change. It benchmarks only the two actual
public workloads (Burst and Pressure from public-inputs.json), three timed
trials per arm. No synthetic cold workload, oracle rebuilding, held-out
mining, A/A expansion or additional qualification experiments. The current
submission.py remains frozen at D.4.3 until the results are reviewed.

The default chronological shortlist has 17 arms (102 timed replays); all
measured variants start with fresh replay state and each has an independent
physical graph bank. Warmups are discarded, setup/capture is outside timing,
the original serial oracle IDs are verified from the F.5S->F.12 evidence
chain and never passed to the engine. Reports give medians, min/max, exactness,
incremental ratios, cumulative ratios and memory. The default randomized
per-arm block schedule avoids 51 separate model loads; it is not a paired
interleaved comparison. Use SCHEDULE='rounds' for a rotated three-round
schedule if stronger control of across-arm drift matters more than startup
time. Three trials are descriptive, not statistical evidence of significance
or a replacement for the existing F.12 qualification.

| Variant | Why retain in final benchmark |
|---|---|
| v0 | Original serial FIFO baseline |
| v2 | Batched decode/static KV, substantial Phase A improvement |
| lean-256-512 | Lean two-tier chunking; improved TTFT/makespan |
| bplus-fast | Prestaging/contiguous fast path; intermediate gains |
| bplus-graph | First ordinary Q1 graph; Pressure gain, historical Burst tradeoff |
| phase-c | Prefix cache isolated from graph replay |
| phase-c-graph | Prefix + graph, Phase D predecessor |
| phase-d-ngram-local | Burst TTFT gain, verify-only guarded local speculation; Pressure tradeoff |
| phase-d43-cooldown | Frozen optimized historical reference |
| phase-f1-logits | Selective logits, useful Pressure reduction and exact stress evidence |
| phase-f5s-canonical-logits | Exact canonical-boundary bridge, NOT a passed performance qualification |
| phase-f6-graph-logits | First prefill graph bank, NOT a passed performance qualification |
| phase-f7-selective-graph | Short captures and batched prefix; useful gains, not fully promoted |
| phase-f9-combined | Exact verify graphs and narrower decode; useful gains, not fully promoted |
| phase-f10-grouped | Added verify/grouped decode coverage; useful further gains |
| phase-f11-combined | Large prefill/folded Q1; full performance/exactness, old A/A failure |
| phase-f12-complete | Qualified final execution path |

INCLUDE_BRIDGES=False excludes the two explicitly unpromoted F.5S/F.6
migration controls, leaving 15 arms / 90 timed replays. Phase A v1_static
was slower than v0; D.2.1 fixed and D.3 graph speculation regressed relative
to the stronger local alternative. F.1 prefix-only, combined and early emit
were independent ablations not promoted by the F.1 full stress selection;
batched prefix is represented in F.7 onward. F.2 fusion, F.3 hybrid, F.4
packing/expansion, F.5 cold SDPA, F.7 budgeted, and F.8 direct-slot variants
are excluded (failed correctness/performance or lower-value tradeoffs).
Do not cherry-pick metrics or omit negative fresh results.

## The critical restriction: do NOT delete source files before freeze

The current F.12 chain recursively validates historical SHA-256 fingerprints.
F.5S's fingerprint covers all then-existing src/**/*.py, even abandoned
implementations. F.6-F.12 add their own source hashes. Moving a file out of
src or editing a pinned file can invalidate the entire historical chain,
even when that file is not executed. Several apparently rejected experiments
are imported by later qualification code. A conservative AST import audit
from the final runner, F.12 qualifier, submission, practice and setup/prepare
entrypoints found 87 reachable Python files (including package initializers
and local imports inside optional branches). This is a conservative import
closure, not an assertion that all are executed in every replay.

### A. Keep permanently in the active engine/evaluation tree

- submission.py, practice.py, metrics.py, tools.py, README.md, requirements.txt.
- public-workloads.json, public-inputs.json, public-oracle.json,
  adapter-canary.json, problem-statement.*, evaluation.*.
- benchmark/setup_t4.py, benchmark/prepare_inputs.py,
  benchmark/requirements*.txt.
- src/model.py, src/baseline.py, src/executor.py, src/request.py,
  src/static_engine.py, src/static_executor.py, src/static_request.py,
  src/kv_cache.py, src/prefix_cache.py, src/cuda_graph_decoder.py,
  package initializers and src/speculative/*.
- src/phase_b_and_c.py, src/phase_d.py (also D.4.3 fallback),
  src/phase_f.py, src/phase_f5s.py, phase_f6_executor.py,
  src/phase_f7.py, src/phase_f9.py, src/phase_f10.py, src/phase_f11.py,
  src/phase_f12.py.
- Graph modules: src/execution/prefill_graph.py, f7_prefill_graph.py,
  extended_prefill_graph.py, bucketed_decode_graph.py, grouped_decode_graph.py,
  exact_verify_graph.py, folded_gqa_graph.py, f12_graph_bank.py.
- Used policy/core modules: src/execution/batched_prefix.py, prefix_plan.py,
  fused_projections.py (the no-fusion runtime is still used), phase_f_config.py,
  f5r_policy.py, f5s_policy.py, f7_policy.py, f9_policy.py, f10_policy.py,
  f11_policy.py, f12_policy.py, f5r_audit.py, phase_f6_policy.py.
- Final benchmark: phase_final_benchmark.py, final_benchmark.ipynb,
  tests/test_final_benchmark.py, final_benchmark_cleanup.md.
- F.12 verification: phase_f_12.ipynb, phase_f12_qualify.py,
  phase_f12_probe.py, tests/test_f12_policy.py, tests/test_f12_graph_bank.py.
- Keep core correctness tests (test_phase_a/b/c/d/d_core/e/f_core/f,
  test_qwen_canary, oracle.py) and used graph tests (prefill, bucketed,
  grouped, exact verify, folded GQA), scheduler and retained policy tests.

### B. Retain for current evidence/reproduction even if not production code

These are NOT safe deletion candidates yet.

- phase_f_tools.py, phase_f41_tools.py, phase_f5_tools.py,
  phase_f5_requalify.py, phase_f5s_benchmark.py, phase_f5s_probe.py,
  phase_f5s_qualify.py, phase_e_tools.py, phase_d_tools.py.
- phase_f6_prefill_probe.py, phase_f7_probe.py, phase_f7_qualify.py,
  phase_f8_probe.py, phase_f8_qualify.py, phase_f9_probe.py,
  phase_f9_qualify.py, phase_f10_probe.py, phase_f10_qualify.py,
  phase_f11_probe.py, phase_f11_qualify.py.
- src/phase_f5.py and src/execution/cold_sdpa.py/f5_policy.py:
  cold SDPA failed, but F.5 replay wrappers still import these and F.1/F.5S
  helpers share the code. The fused_projections module also has a kept no-fusion path.
- src/phase_f41.py and src/execution/f41_policy.py: rejected separate
  packing but phase_f.make_phase_f has a conditional import and historical
  oracle/replay utilities depend on f41_policy. Keep until a deliberate
  post-freeze dependency refactor.
- src/phase_f8.py, src/execution/direct_prefill_graph.py, f8_policy.py:
  rejected F.8 direct-slot execution but F.9/F.12 use F.8 validation/snapshot
  helpers; the conservative import closure includes these modules.
- All source fingerprints and historical JSON chain listed below.

After freeze, separate the minimal runtime from evidence validation,
consolidate common helpers and define an explicit frozen dependency manifest.
Do not just remove imports or change an old validator to ignore missing hashes.

### C. Archive candidates after final benchmark and freeze (not irreversibly delete)

These unsuccessful/diagnostic runners are outside the current final
benchmark/F.12 import closure. They consumed time but preserve valuable
negative results and lessons (FP16 ties, repair critical path, GEMM cliff).
Archive code, notebooks and corresponding result files together.

| Branch | Root runners/notebooks | Reason |
|---|---|---|
| A exploratory | benchmark_phase_a.py, baseline.ipynb, phase_a.ipynb | Final runner reproduces baseline and v2; keep original data |
| D.3 microbench | phase_d3_microbench.py, phase_d_3.ipynb | Fixed Q5 graph regressed end to end; keep D.4.3 evidence |
| F.0/F.2 | phase_f_microbench.py, phase_f_2.ipynb | Fusion gain did not survive controls |
| F.3/F.3R | phase_f3_probe.py, phase_f3r.py, phase_f3r_next.py, phase_f3r_adaptive.py, phase_f3r_tie_recovery.py, phase_f3r_qualify.py, phase_f3r_recovery_qualify.py; all phase_f_3*.ipynb | Hybrid FP16 drift/recovery gap failures; no production use |
| F.4.1/2/3 | phase_f_4_1.ipynb, phase_f_4_2.ipynb, phase_f_4_3.ipynb, phase_f42_probe.py, phase_f43_probe.py | Packing, expansion and deadline targets not met |
| F.5 cold SDPA | phase_f5_probe.py, phase_f_5.ipynb | Numerical drift in full scheduler; keep F.5R/F.5S helpers |
| F.8 direct-slot | phase_f_8.ipynb | No meaningful win versus F.7; DO NOT remove imported F.8 Python modules yet |

Further archive candidates only after the dependency/fingerprint freeze:
src/execution/hybrid_executor.py, hybrid_plan.py, f3r_plan.py,
f3r_next_plan.py, f3r_adaptive_plan.py, f3r_tie_plan.py, f3r_qualify_plan.py,
f3r_recovery_qualify_plan.py, packed_prefill_executor.py, f42_policy.py,
f43_policy.py. These are outside the conservative active import closure,
but **are currently hash-pinned**. Also archive their matching test files:
tests/test_hybrid_*, tests/test_f3r_*, tests/test_packed_prefill_executor.py,
tests/test_f43_policy.py (after preserving a runnable archive).

Old successful notebooks (phase_b_and_c, phase_d_2_1, phase_d_4,
phase_d_4_3, phase_e, phase_f_1, phase_f_5_requalify, phase_f_5s, phase_f_6,
phase_f_7, phase_f_9, phase_f_10, phase_f_11) can later be moved to a
historical notebook folder; retain them for the project report and the
ability to reproduce optimization history. Keep colab.ipynb as participant
setup reference. Keep final_benchmark.ipynb and phase_f_12.ipynb active.

## Result-file retention

**Never delete the qualified evidence chain before freeze and reproducibility review:**

- results/phase_f5s_numerical_20261230T111617443356Z.json
- results/phase_f6_all_20261230T183052597246Z.json
- results/phase_f7_all_20261230T192531037090Z.json
- results/phase_f9_all_20261231T111439131599Z.json
- results/phase_f10_all_20261231T200422153232Z.json
- results/phase_f11_all_20270101T064003463564Z.json
- results/phase_f12_all_20270101T075513620474Z.json
- results/phase_f12_all_20270101T075513620474Z_numerical.json
- the three matching phase_f12_all_*_memory_*.json reports
- final_public_benchmark_<timestamp>.json and matching CSV when generated.

Retain results/baseline.json, phase_a.json, phase_b.json, phase_b_plus.json,
phase_c.json, phase_c_graph.json, phase_d43_gate/bench/stress JSONs,
phase_d3_gate/bench/stress JSONs, phase_f1_gate/bench/stress/selection JSONs,
practice.json and phase_e_diagnostics.json as report/reproducibility evidence.
Keep the input/oracle fixtures unchanged. Historical pilot results (F.0/F.2,
F.3R, F.4, F.5 cold-SDPA, noisy F.5S timing, F.8) can be archived rather
than left in the live results folder, after integrity checks.

Generated __pycache__ directories and .pyc files are reproducible caches,
not benchmark evidence. They are the only clearly disposable files without
a retention concern. Do not delete original input JSONs, raw results or
model caches needed to reproduce a disconnected Colab run.

## Recommended freeze sequence

1. Run final_benchmark.ipynb as supplied; review all raw rows, three-trial
   min/max, incremental comparisons and F.12 public correctness/coverage.
2. Confirm F.12 remains the chosen final candidate. Preserve the final
   summary and historical qualification chain with SHA-256 hashes in a
   permanent reproducibility manifest; retain a full snapshot or git commit
   of the pre-cleanup project.
3. In a separate authorized edit integrate F.12 into submission.py and
   retain D.4.3 as fallback. Verify minimal dependencies, production
   lifecycle and the existing numerical contract.
4. Only after successful integration and validation, move rejected
   experiment modules/notebooks/results/tests to an organized archive
   outside the active src tree. Preserve historical relative paths inside
   that archive so the original proof can still be reproduced.
5. Rerun core tests and the archived-proof verifier from its preserved
   snapshot. Ensure the normal entrypoint works without the archived branch.

No files have been deleted, moved, frozen or integrated by this task.
