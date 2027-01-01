# Phase F.12 freeze and repository consolidation — implementation plan

**Status:** ready for implementation review; not yet integrated. Stop optimization research. The next code changes are release engineering, not a new inference phase.

## 1. Evidence and decision

Source: `results/final_public_benchmark_20270101T101600257989Z.json` (SHA-256 `aa2cf0c2022149805080cacd8fe25d60401803e6d15e9f40ca73450907fa465c`). Rechecked the 11 evidence-file digests, fixture, canary and benchmark-runner digests against its manifest on the local filesystem; all match. Also ran `phase_final_benchmark.verified_manifest()` locally: the full historical qualification verifies as qualified, including the pinned numerical digest and expected 57 additional captures. All 17 workers exited successfully; all 102 timed replays are exact and contain no reported errors. All three trials per variant per public workload are present. The final decision is `ready-for-freeze-review`, not automatic promotion. The randomized independent-worker block schedule provides descriptive three-trial medians, not controlled adjacent A/B significance.

### Chronological public evolution

Medians in ms; gap refers to Pressure p95 worst gap. Delta is makespan reduction relative to the immediately preceding listed variant, so a negative number is a regression (not necessarily an isolated causal ablation).

| Variant | Burst TTFT | Burst makespan | Delta | Pressure TTFT | Pressure makespan | Delta | Pressure gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0` | 8450.60 | 11752.72 | — | 12224.07 | 13582.59 | — | 434.90 |
| `v2` | 2687.98 | 3768.49 | +67.94% | 3385.70 | 4310.74 | +68.26% | 92.11 |
| `lean-256-512` | 1608.33 | 2686.25 | +28.72% | 2169.11 | 3397.88 | +21.18% | 111.19 |
| `bplus-fast` | 1665.81 | 2720.52 | -1.28% | 2018.73 | 3348.63 | +1.45% | 104.76 |
| `bplus-graph` | 1598.30 | 2604.73 | +4.26% | 2077.65 | 3058.41 | +8.67% | 90.49 |
| `phase-c` | 1392.68 | 2435.72 | +6.49% | 2119.90 | 3419.63 | -11.81% | 103.01 |
| `phase-c-graph` | 1416.90 | 2400.05 | +1.46% | 1917.38 | 2881.53 | +15.74% | 85.57 |
| `phase-d-ngram-local` | 1155.42 | 2242.64 | +6.56% | 2369.13 | 3476.06 | -20.63% | 128.73 |
| `phase-d43-cooldown` | 1162.47 | 2199.85 | +1.91% | 1924.86 | 2967.00 | +14.64% | 90.60 |
| `phase-f1-logits` | 1151.92 | 2214.99 | -0.69% | 1873.31 | 2793.15 | +5.86% | 85.30 |
| `phase-f5s-canonical-logits` | 1149.76 | 2273.53 | -2.64% | 1751.91 | 2643.45 | +5.36% | 83.27 |
| `phase-f6-graph-logits` | 1146.89 | 2184.43 | +3.92% | 1881.92 | 2866.72 | -8.45% | 87.28 |
| `phase-f7-selective-graph` | 1113.30 | 2162.83 | +0.99% | 1926.02 | 2901.54 | -1.21% | 97.97 |
| `phase-f9-combined` | 1093.71 | 2043.05 | +5.54% | 1865.28 | 2602.79 | +10.30% | 86.45 |
| `phase-f10-grouped` | 971.23 | 1802.65 | +11.77% | 1762.41 | 2503.41 | +3.82% | 88.89 |
| `phase-f11-combined` | 880.92 | 1673.24 | +7.18% | 1506.22 | 2180.50 | +12.90% | 77.12 |
| `phase-f12-complete` | 882.55 | 1672.74 | +0.03% | 1543.03 | 2221.19 | -1.87% | 76.74 |

F.12 vs serial v0: Burst TTFT 89.56% lower, makespan 85.77% lower (7.03x throughput), Pressure TTFT 87.38% lower, makespan 83.65% lower (6.11x throughput), worst gap 82.35% lower. F.12 vs frozen D.4.3: Burst TTFT 24.08% lower, makespan 23.96% lower; Pressure TTFT 19.84% lower, makespan 25.14% lower, gap 15.30% lower. Throughput is 172.17 and 144.07 tokens/s respectively, +31.51% and +33.58% vs D.4.3. Pressure gap 76.74 ms clears the historical 85 ms target. These are practice results, not predicted official hidden scores.

### Which milestones actually matter

- v2 delivers the largest first jump by static KV and batched decoding. Lean chunking improves TTFT and throughput but lengthens Pressure gap. B+ fast is a useful precursor; B+ graph makes Pressure faster. C demonstrates prefix reuse; C-graph is the better execution path in this benchmark.
- D local speculation improves Burst but sharply worsens Pressure (128.73 ms gap). D.4.3 cooldown corrects that and is the first verified frozen reference; C-graph is still slightly faster on Pressure in this particular run. Preserve both.
- F.1 selective logits improves Pressure; F.5S canonical cold boundaries are a correctness requirement revealed by held-out exact ties, not a universal latency improvement. F.6 and F.7 are migration milestones (prefill graph infrastructure and batched prefix), not fully qualified promotions. Their public Pressure results regress vs F.5S. Retain them, rather than falsely presenting a monotonic curve.
- F.9 adds exact-shaped verification and narrower ordinary Q1, F.10 groups Q1 and extends verification coverage, F.11 folds native KV GQA and captures large prefills. These are meaningful late-stage gains. F.11 met speed/exactness targets but failed its original A/A stability gate.
- F.12 closes remaining eager paths and retires five superseded graph captures. The earlier qualified F.12 file `results/phase_f12_all_20270101T075513620474Z.json` passed 25 workloads, all 20 tie targets, three fixed stress cases, 96 measured replays, all seven A/A metrics, memory, recovery and non-regression gates. It showed positive paired Pressure makespan gain (29.76 ms) and worst-gap gain (4.66 ms) vs F.11, without a clear incremental-win declaration. The new block run is not a substitute for that qualification.

### Why freeze F.12 instead of F.11

| Public workload | Counter per replay | F.11 | F.12 |
|---|---|---:|---:|
| Burst | Prefill graph calls / total | 6/16 | 16/16 |
| Burst | Exact verify graphs / total | 12/12 | 12/12 |
| Burst | Optimized ordinary Q1 / total | 27/27 | 27/27 |
| Pressure | Prefill graph calls / total | 16/28 | 28/28 |
| Pressure | Exact verify graphs / total | 5/8 | 8/8 |
| Pressure | Optimized ordinary Q1 / total | 36/36 | 36/36 |

All three repeats have these counts; neither arm invokes serial target recovery in these public workloads. Burst Stage A recheck calls/rows stay 5/6; Pressure stays 1/1. F.12 has eliminated the observed eager prefill and verification misses without changing public recovery counts. There is still an authoritative frozen Q1 recheck path, and arbitrary legal hidden shapes can use eager or original Q1 fallbacks.

F.11 is genuinely lower on fresh public Pressure median makespan (2180.50 vs 2221.19 ms, +1.87% F.12) and TTFT (1506.22 vs 1543.03 ms, +2.44% F.12). Makespan ranges 2173.23–2206.32 and 2201.42–2225.88 ms overlap only slightly. Burst makespan is essentially tied (1673.24 vs 1672.74 ms), and F.12 improves Pressure gap (77.12 to 76.74 ms). Do not call the differences significant or dismiss them as proven noise: F.11 ran last in a separate process, F.12 12th. Freeze F.12 because of its passed controlled full qualification, complete observed graph coverage, and comparable public latency; retain F.11 as a milestone, not as the selected adapter.

Memory: F.12 peak allocated Burst/Pressure = 3691.19/3676.11 MiB vs D.4.3 3730.85/3730.91 MiB, and serial v0 3071.02/3080.76 MiB. F.12 is not lower-memory than the serial baseline. Independently measured device-free residency after warmup is 10127.81 MiB (F.12), 10129.81 (F.11), 10699.81 (D.4.3): F.12 uses ~572 MiB more device memory than D.4.3 after warmup despite lower allocator peaks. Earlier qualification separately measured +696 MiB capture device delta vs D.4.3 and +48 vs F.11. The fresh run's arm setup/capture wall times are 7.54 s F.12, 8.44 s F.11, 0.22 s D.4.3. Report both startup and steady-state memory; capture/warmup are outside official timing. The allocator +32 MiB gate is not a bound on total driver memory.

## 2. Freeze scope: one adapter, one controlled ablation, no new optimization

Original challenge contract: fresh engine on every `make_engine(context, variant)` call, synchronous host-ready emissions, precise budgets even through EOS, max eight commits/request/step, no future arrivals or cross-replay prompt-derived cache, up to 8 active requests, 1–768 prompt tokens, 1–64 output tokens. Shape-only dispatch based on actual arrived state is allowed. Judge context supplies target, device, eos_id and max_active; no artifact or extra field may be assumed.

- `optimized`: exact `phase-f12-complete` path (`src/phase_f12.py` -> F.11/F.10/F.9/F.7/F.6/F.5S/F.1 -> D.4.3). Preserve selective logits, batched prefix, canonical cold cap 128, cached 256/512 two-tier chunks, 16-token prefix blocks, original no-fusion math SDPA/cached backend, n-gram local speculation (max draft 4, min batch drafts 2, coverage .35), verification-only margin .125 and original Q1/serial fallback, early emit, prefill gate and cooldown. F.7 second-prefill budgeted mode remains off. No new kernels, guard, scheduler or shape fitting.
- `ablation`: recommended `phase-f12-eager-verify`, a single mechanism switch: use the same F.12 scheduler, prefill graphs, folded ordinary Q1, proposal/acceptance/Stage A, and exact same graph pool; pass an empty verification graph view so F.9 `_verify_forward` falls back to its existing eager-shaped call. Keep F.12 physical capture inventory identical during this controlled ablation to isolate replay dispatch rather than capture/residency; disclose that startup/memory would differ if unused captures were omitted. The existing `phase-c-graph` is still retained in the 17-arm history, but is no longer a clean one-mechanism ablation for F.12. Check both arms use equivalent math/guard and independently match the oracle. If the ablation fails, stop and review (do not silently relabel a worse variant). This is a proposed release decision, not measured yet.
- Never consult `results/`, public fixture/oracle IDs, workload names, cohort, target answers or timing data from inside the submitted runtime. Fixed graph shape tables come from qualification once, keyed strictly by live `(old, chunk, final)` and exact verify state / valid slot layout / decode length. No dispatch based on request IDs or inferred fixture identity. Unseen shapes naturally use qualified existing fallback routes; no new dynamic capture during timed steps.

## 3. Stage 0 — Preserve a reproducible pre-freeze snapshot

Before changing paths or imports:

1. Record all relevant source, test, fixture, notebook and raw JSON files with SHA-256; preserve current D.4.3 `submission.py`, `practice.json`, diagnostics and README. Check tree for unrelated files, secrets and bulky caches; do not blindly add everything to Git. Create a reviewed checkpoint commit/tag `pre-f12-freeze` or equivalent immutable full-layout archive if Git metadata is unavailable. Store the complete F.5S→F.12 chain (including F.12 numerical/memory sidecars) and final benchmark JSON, with original paths and SHA-256 digests. Validate from the archived checkout/root using the unchanged `phase_final_benchmark.verified_manifest()` and offline summarizer. Preserve the original evidence bytes, including historical Colab paths; resolve local path by filename and digest.
2. `phase_f5s_qualify.fingerprint_sources` includes all `src/**/*.py`, including rejected implementations, and newer validators chain the earlier evidence. Adding/moving/removing files changes this source tree. Do not edit old validators to ignore missing/changed code or claim that historical hashes match a refactored runtime. An isolated reproduction snapshot or Git tag must preserve original relative paths and dependencies. New release gets its own explicit manifest of runtime dependencies, configuration and source hashes referencing original evidence digests. Snapshot proof and new runtime proof are distinct.
3. Derive `public_milestones.csv` and concise plots/table from JSON, optionally raw counters, without running the GPU benchmark again. Never overwrite original evidence or cherry-pick the best trial. The local results folder currently has the complete final JSON, not the exported CSV; JSON is authoritative.

## 4. Stage 1 — Freeze runtime config and ownership; integrate submission

Proposed new files (names can be adjusted to existing style): `src/execution/f12_frozen_config.py`, `src/execution/f12_runtime.py`, `tests/test_frozen_f12.py`. Keep original implementation files intact where possible; use the existing `RuntimeBank` and `make_phase_f12` rather than rewriting inference.

- Take explicit, immutable runtime-only config from the verified F.12 plan, preserving exact capture order and the F.7 costs map (even though budgeted=False). Pin model revision `8faed761d45a263340a0528343f099c05c9a4323`, torch `2.12.0+cu126`, transformers `5.15.1`, FP16 eval T4 (SM75), max active 8 / max seq 840. No inference-time proof parsing. Check 24 prefills + 30 exact verify + 3 folded GQA = 57 extra captured graphs, excluding the unchanged original Q1 graph. Retain two Q1 and three group signatures as metadata only, not owning captures. Folded uniform 256/544/800 routes and six route mappings are frozen. Preserve F.11 base keys if needed by the historical registry; exclude proof-only counts, workload labels, archive evidence, probe targets and oracle tokens from release runtime.
- Use one model-lifetime runtime owner with `get_shared_graph_runtime` (same cache storage as engine) and `RuntimeBank(compact=True)`, shared CUDA graph pool and stream as qualified. Capture during first factory preparation before warmup/timing, not within `step()`. Reuse compiled graphs, but reset cache contents, metadata and buffers on every fresh factory. New queue, prefix trie, n-gram index, counters, request slots and speculative state; graph output ownership and stream ordering preserved. Validate no overlapping live replay uses shared cache; invalidate owners on model/device/dtype/cache identity or configuration change. No stale id-only keys, no use-after-close; teardown bank before clearing shared frozen graph runtime. Fail closed on capture corruption or invalid runtime; ordinary unsupported shapes use original routes. Capture count is asserted; do not silently mark D.4.3 as F.12.
- An independent ablation view changes only the exact verify mapping, not the shared bank. Both factories return a fresh engine; guard authority and fallback unchanged; capture setup and warmup outside timed windows. For one-model sequential judge calls, reuse graph residency; for reference baseline switch and benchmark independent arms, explicitly release all F.12 and frozen graphs first. Never include unneeded advanced graph residency in v0.
- Change `submission.py` to `OPTIMIZED_ENGINE = 'phase-f12-complete'`, named ablation, frozen options and lazy adapter import. Expose only `optimized` and `ablation`; invalid variant raises. Keep protocol and judge context compatibility. Preserve D.4.3 historical constructor separately, independent of submission constants; don't retroactively change definition of a benchmark arm.

## 5. Stage 2 — Validate release, not another exploratory benchmark

- Run CPU tests/import checks, frozen config equality against qualified runtime plan offline, mock graph ownership, unknown variant and fresh state checks, unchanged submission protocol, no artifact access in runtime. Update D.4.3-specific tests to check D.4.3 historical variant separately; keep invariant tests rather than removing assertions. Exercise empty arrivals, EOS as normal, 1/non-aligned/max prompt, output 1/64, distinct/repeated prefixes, queued >8, unseen graph shapes, changed context/model, graph-bank reset after warmup, stage A, stale output and slot ownership. Use existing cases; no new experimental search.
- Run pinned T4 adapter smoke with original canary and mixed graph/fallback shapes. Reuse the existing 25-workload / 20-tie / 3-fixed-stress evidence as reference and rerun **the integrated optimized adapter** once per existing workload/stress case to ensure no regression due to lifecycle/import changes. No oracle regeneration if valid existing references are available, new shape studies, new stress mining or 96-trial research qualification. Same tokens, same length and no more authoritative recovery than original F.12. Unseen shapes must work, not necessarily use graphs. Tests check factory warmup/timed separation, exact coverage on known trajectories, no inherited prefix/requests, no extra captures in timed window.
- Modernize `phase_e_tools.py` (or new benchmark runner under `benchmark/`) and its `TrackedFactory`: current D.4.3-only telemetry assertions, Q1-only ablation assumption and `clear_shared_graph_runtimes` cleanup are incompatible with F.12. Add validated new lifecycle teardown and F.12-specific counters; old runner unchanged in archive. Keep `practice.py` driver and `metrics.py` nearest-rank definitions. Official mandatory warmup uses the two 32/160-token requests. Reset allocator peak after warmup before timed replay. Three trials each baseline(v0), optimized(F.12), ablation(eager verify), Burst and Pressure -> 18 measured replays, rotated order (not a 17-arm rerun). Use pinned public inputs and compare independent exact IDs, not optimized outputs. Keep result schema unchanged, including host commit timestamps and peak allocated GPU MiB, separate telemetry sidecar. Save incomplete evidence separately; only replace `results/practice.json` after all 18 validate.
- Expect 100% exactness, complete known-shape execution coverage for optimized, eager-only verify (zero verify graph calls yet nonzero verifies) in ablation, correct synchronous streaming, no new recovery, captures outside timing and sane device headroom. Compare official practice medians and min/max to final benchmark and F.12 qualified bands; inspect material regressions rather than insisting on exact latency reproduction across sessions. Historical target: public Pressure gap <=85 ms, D.4.3 improvements >=18% Burst makespan / >=15% Pressure makespan / >=10% Burst TTFT and Pressure gap on matched benchmark, allocator/reserved +32 MiB relative to historical references. Use the archived qualified paired evidence for these comparisons; if release timings or recovery show a material change, pause, investigate correctness/lifecycle and optionally rerun three matched D.4.3 trials only (no tuning). Hidden correctness/score remains unmeasured. Do not call F.12 frozen in the released adapter until integrated validation passes.

## 6. Stage 3 — Organize the repository around the 17 supported milestones

Keep the existing `src` import topology initially; moving internals needlessly increases risk. Use a single explicit milestone registry with immutable configurations and one common public replay driver. Registry includes all 17 arms and exact prior graph inventories (F.11 53, F.12 57; never benchmark F.11 on the F.12 union bank). Each variant gets its own worker; release-only adapter does not import the registry. Historical source archive and new registry should support rerunning the final benchmark from documented commands; no inference-time reliance on archived JSON.

Suggested final tree (paths required by problem statement remain at root):

```text
README.md                  concise install, practice, design, milestones and archive links
submission.py              two judge variants; no research flags
requirements.txt
practice.py / metrics.py / tools.py
public-*.json / adapter-canary.json / problem-statement.* / evaluation.*
report.pdf                 team-written 3–5 page report, later
src/
  baseline.py / static_engine.py / model.py / executor.py / request.py / ...
  phase_b_and_c.py / phase_d.py / phase_f.py / phase_f5s.py
  phase_f7.py / phase_f9.py / phase_f10.py / phase_f11.py / phase_f12.py
  execution/               reusable graph kernels, prefix/guard policies, release config/owner
  speculative/             n-gram and guarded verification
benchmark/
  setup_t4.py / prepare_inputs.py / requirements-t4.txt
  milestones.py            17 named immutable variant configurations
  public_milestones.py     public 3-trial driver (phase_final_benchmark successor)
  public_submission.py     official baseline/optimized/ablation runner + validator
notebooks/
  final_benchmark.ipynb / submission_benchmark.ipynb / colab.ipynb
  milestones/              old successful phases (or linked archive snapshots)
tests/                     active baseline, scheduler, cache, graph, release and runner tests
results/
  practice.json            official final raw JSON, only after validation
  final_public_benchmark_20270101T101600257989Z.json
  public_milestones.csv / submission_diagnostics.json
  f12_freeze_manifest.json
  qualification/           F.12 final proof + references/digest links to full archive

docs/
  architecture.md / optimization_history.md / reproducibility.md
archive/
  README.md                what was parked, why, evidence and exact reproduction commands
  experiments/             unsuccessful code, notebooks, matching tests and results by phase
  historical/              pinned checkpoint reference or original-layout standalone snapshot
```

### Retention rules and concrete branch mapping

| Retain active implementation | Archive for evidence/reproduction, not production |
|---|---|
| v0/v2 and B/C engines: `src/baseline.py`, `src/static_engine.py`, `src/phase_b_and_c.py`, model/cache/graph foundations | earlier A microbench and notebooks; unused v1 variant only after separating shared code |
| D local, D.4.3: `src/phase_d.py`, `src/speculative/*`, D guard and scheduling | D.3 fixed-shape verify pilot, unselected D ablations; D.2.1/D.4.3 historical notebooks/results preserved |
| Selective logits, canonical boundaries: `src/phase_f.py`, `src/phase_f5s.py`, relevant policies, batched prefix and no-fusion path | cold-SDPA experiments F.5/F.5R; archive their failed numerical/timing results; selective-logits and canonical evidence retained |
| F.6/F.7 graph foundation: `phase_f6_executor.py`, `phase_f6_policy.py`, `src/phase_f7.py`, prefill and selective prefill graphs | original probe/qualifier scripts preserved in reproduction snapshot; keep F.6/F.7 variants runnably registered |
| F.9–F.12 cumulative runtime, `bucketed_decode_graph.py`, `exact_verify_graph.py`, `grouped_decode_graph.py`, `extended_prefill_graph.py`, `folded_gqa_graph.py`, `f12_graph_bank.py`, their used policy helpers | F.8 direct-slot rejected branch; F.9/F.10/F.11/F.12 qualification harnesses and source evidence remain reproducible, no longer clutter main root |
| Core correctness and all retained milestone tests, final benchmark and F.12 bank/policy tests | Tests specific to removed branches stay with runnable archived experiment |
| Retained evidence: F.5S–F.12 chain + final public benchmark + D.4.3 practice qualification | F.0/F.2, F.3/F.3R, F.4.1/2/3, F.5 cold backend, F.8 direct-slot experiment notebooks/runners/results |

**Dependency traps:** `phase_f6_executor.py`/`phase_f6_policy.py` are root-level files still imported by F.7; keep/move with import updates. `src/phase_f.py` calls into `f41_policy.py`; F.5S/qualifier helpers reach some F.4.1/F.5/F.8 modules. `fused_projections.py` has an active no-fusion runtime. F.9–F.12 qualifiers rely on F.8 helpers despite parking direct-slot graphs. Isolate or relocate only after import/call-site audit, separating general helpers from experiments. Preserve pure policy utilities used by retained runtime. Detailed initial candidates are already in `final_benchmark_cleanup.md`. Don't blindly archive a phase by filename prefix; compute transitive closure from adapter, 17 registry constructors, official driver, final runner, tests, package initializers and optional imports. Move one coherent group at a time, update imports and notebook paths, run import/tests and offline evidence validation. The historical snapshot must remain runnable independently.

Candidate moves when verified outside active dependency closure: `phase_f_microbench.py`, `phase_d3_microbench.py`, `phase_f3_probe.py`, `phase_f3r*.py`, `phase_f42_probe.py`, `phase_f43_probe.py`, `phase_f5_probe.py`, their notebooks/JSON; then `src/execution/hybrid_executor.py`, `hybrid_plan.py`, `f3r*_plan.py`, `packed_prefill_executor.py`, `f42_policy.py`, `f43_policy.py` and matching tests. Separate F.41, cold SDPA and F.8 once helper consumers are migrated. Keep no duplicate generated bytecode, caches, partial temporary runs or local model weights in the release tree; review before deleting, do not delete raw research evidence. Preserve root-level compatibility commands where helpful (small forwarding scripts, not duplicated implementations).

## 7. Finish and handoff

Implement in reviewable changes: (1) evidence checkpoint, frozen config/runtime and tests; (2) judge adapter, official runner and notebook; (3) integrated T4 validation and publish official raw evidence; (4) dependency-safe archive, README/design/history docs and rerun offline checks, smoke/public acceptance if cleanup affected runtime; (5) final freeze manifest and reviewed release tag only after acceptance. No more F.13-style experimental branches. Keep previous checkpoint as rollback. Reproduce the official `results/practice.json` from clean checkout using one documented command; ensure report.pdf is team's own report, required paths exist, and GitHub URL/full SHA refer to validated release. Do not push or publish until user authorizes it.

**Current plan only:** no submission switch, no moves/deletes, no benchmark reexecution, no tags. F.12 selected for freeze review; implementation and integrated pinned T4 validation are next.
