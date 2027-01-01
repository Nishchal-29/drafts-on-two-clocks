# Drafts on Two Clocks · Participant kit

Start with the [participant problem statement](problem-statement.pdf) and the [scoring rules](evaluation.pdf). The [public workload](public-workloads.json) defines the prompts and arrivals. The [Colab notebook](colab.ipynb) prepares tokenized inputs and checks the T4 setup. Start your adapter from [submission.py](submission.py) and check the worked [synthetic token example](adapter-canary.json).

## Prepare the public inputs

Tokenization needs only a CPU. Run these commands from the extracted kit, or use the notebook.

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

For GPU experiments, select one hosted Colab NVIDIA T4 and run:

```bash
python benchmark/setup_t4.py
```

This script removes Colab's potentially incompatible TorchAudio package (not required for text inference), installs the pinned requirements including TorchVision, and verifies the Qwen2 import and a CUDA tensor operation. The Colab notebook runs the same setup script. If the check fails, stop before collecting GPU timings.

## Frozen Phase D.4.3 candidate (Phase E)

The judge entry point is `submission.make_engine(context, variant)`. Each invocation returns a fresh engine with replay-local state. The adapter has only two supported variants:

| Variant | Implementation |
| --- | --- |
| `optimized` | `phase-d43-cooldown`: Phase C plus guarded local n-gram speculation |
| `ablation` | `phase-c-graph`: the same static KV cache, prefix cache, two-tier lean prefill and Q=1 CUDA Graph, without speculation |

The frozen optimized settings are max draft 4, min batch drafts 2, min draft coverage 0.35, logit margin 0.125, verification-only guard with Q=1 then serial fallback, eager multi-token verification, early emission, active-prefill gate and one-step post-prefill cooldown. Ordinary Q=1 decode still uses the CUDA Graph. Unconditional prefill deferral is disabled; the existing narrow recheck/readmission exception is retained. All prior experimental variants remain available through `phase_d_tools.py`; they do not change the adapter's selection.

### Reproduce the public practice run on Colab T4

Use [phase_e.ipynb](phase_e.ipynb) (mount Drive, select one T4, and run all cells), or from the project directory on the pinned T4:

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python -u phase_e_tools.py run
```

The runner uses the supplied-style serial FIFO baseline in `src/baseline.py` (single-request forwards, 128-token prefill), the current adapter for both candidate variants, and the driver in `practice.py`. It checks the pinned canary and independent greedy oracle, then collects three timed, warmed-up, fresh-state trials per variant for both public workloads (18 total). Variant order rotates across trials. The streaming contract checker immediately forwards commits and validates release IDs, synchronous emissions, Python integer tokens, token budgets and the eight-commits-per-step limit.

Successful runs create:

- `results/practice.json` — required raw environment, token IDs, scheduled arrivals, commit timestamps and peak allocated memory.
- `results/phase_e_diagnostics.json` — configuration, input fingerprints, independent oracle evidence, per-trial metrics/counters and median comparisons. This is not part of the required raw schema.
- Notebook only: `results/phase_e_summary.csv`, `results/phase_e_trials.csv`, and `results/phase_e_counters.csv`.

To check the saved raw JSON without loading the model or running a GPU:

```bash
python phase_e_tools.py validate
python -m unittest -v tests.test_phase_e tests.test_phase_d_core
```

The validator checks all 18 trials, timing/release rules, the pinned environment, exact baseline equality, and the matching independent oracle sidecar when present. An unsuccessful run writes incomplete evidence to `results/practice.partial.json`, leaving any existing complete `practice.json` untouched. Public medians and latency-eligibility checks are practice evidence only, not official hidden-test scores.

Phase E freezes this candidate while leaving room for future experimental branches. The technical report is intentionally deferred.

## Phase F: experimental execution optimizations

The frozen Phase E adapter remains unchanged. See [the refined Phase F plan](phase_f_plan.md) for the profiler, selective logits, prefix-copy changes, storage-sharing projection fusion and future hybrid-batching gates.

On the pinned Colab T4, copy the updated project and run [phase_f_1.ipynb](phase_f_1.ipynb) first (F.0 and F.1), then [phase_f_2.ipynb](phase_f_2.ipynb) (F.2). Both stream live progress and show timing, exactness and counter tables. The second notebook reads the first notebook's validated base selection; only fusion candidates with a measured microbenchmark improvement advance to replay validation. The experiments write `results/phase_f*` files, not `results/practice.json`.

The dependency-free experiment tests can also run locally:

```bash
python -m unittest -v tests.test_phase_f_core
```

With the pinned PyTorch/Transformers environment, the notebooks additionally run the CPU tensor tests in `tests.test_phase_f`. Model-level exactness and performance still require the T4 runs. F.3 begins with a separate hybrid numerical-drift probe, not a scheduler change.

### Next experiment: standalone F.3 probe

Run [phase_f_3.ipynb](phase_f_3.ipynb) on the pinned T4. The completed F.0-F.2 results leave `phase-d43-cooldown` frozen; F.2 fusion is parked and selective logits is folded into the new experiment. The notebook tests both unpadded and multiple-of-eight forwards, raw and Stage A-rechecked decode, full-budget greedy continuation against the pristine oracle, and the 32-shape interleaved latency sweep. It reports a conservative >=15 ms crossover against the selective-logit control. Scheduler integration is deferred until measured evidence clears the gate.

```bash
python -m unittest -v tests.test_hybrid_plan tests.test_hybrid_executor
python -u phase_f3_probe.py --prompts 20 --repeats 5 --out results/phase_f3_probe.json
```

The probe saves incremental evidence to `results/phase_f3_probe.json`; notebook tables/CSV files show first mismatches, decode versus prefill KV drift, timings, memory and candidate shapes. A completed no-go result is not an execution error.

### Next experiment: F.3R numerical consistency and cliff diagnosis

F.3 completed with a numerical no-go: the ordinary control and both hybrid
padding modes each failed one full-budget case on the same `s0` output offset.
Run [phase_f_3r.ipynb](phase_f_3r.ipynb) on the pinned T4. The first experiment
prints the pristine per-offset top-two logits/margins, reproduces both failure
contexts, and profiles the C=256 latency cliff with matched controls. Review
these results before enabling the validation cell. Do not assume an FP16 tie,
SDPA fallback, repair rate or latency improvement before measuring it.

```bash
python -m unittest -v tests.test_f3r_plan tests.test_hybrid_plan
python -u phase_f3r.py --stage diagnose
# Only after reviewing the diagnosis:
python -u phase_f3r.py --stage validate --repeats 5
```

Validation is unpadded, compares raw and two downstream guard thresholds
plus Stage A + downstream, covers B=1..7 with consecutive hybrid steps,
and holds decode state fixed across chunk sizes in its timing sweep. It uses
the existing serial repair implementation, not benchmark oracle predictions.
All evidence is written under `results/phase_f3r_*`; the old F.3 evidence,
production scheduler, and frozen submission are unchanged. No-go is valid.

### Next experiment: F.3R regression-only guard and GEMM boundary pilot

After the completed F.3R diagnosis, run [phase_f_3r_next.ipynb](phase_f_3r_next.ipynb)
on the pinned T4. It checks both original numerical failures with an extra
0.015625 threshold and conditional persistent taint monitoring, then compares
packed rows near 256 with the original C=256 hybrid. It also measures complete
prompt processing (including residual chunks) and full-budget exactness.

```bash
python -m unittest -v tests.test_f3r_next tests.test_f3r_plan
python -u phase_f3r_next.py --stage regressions
python -u phase_f3r_next.py --stage boundary --repeats 5
```

The prerequisites are the complete matching diagnosis and regression JSONs.
The new results are `results/phase_f3r_regressions.json` and
`results/phase_f3r_boundary.json`. Pilot eligibility is not dispatch approval;
do not use the original 56-shape F.3R.3 gate to authorize capped shapes.

### F.3R.4 — Adaptive hybrid dispatch and numerical recovery

The boundary pilot confirmed that packing at most 256 rows saves mixed-step
time, but an unconditional cap adds a costly step for final 256-token chunks.
Serial repair also dominated raw savings. Run
[phase_f_3r_adaptive.ipynb](phase_f_3r_adaptive.ipynb) on the pinned T4 next.
The notebook uses unique output paths, preserves the previous evidence, and
independently replays both historical regressions (even if the old regression
JSON was interrupted or overwritten).

```bash
python -m unittest -v tests.test_f3r_adaptive tests.test_f3r_next tests.test_f3r_plan
python -u phase_f3r_adaptive.py --stage recovery --repeats 3
python -u phase_f3r_adaptive.py --stage validation --suite pilot --repeats 3
# After inspecting the pilot, run the expanded grid with a distinct output:
python -u phase_f3r_adaptive.py --stage validation --suite full --repeats 3 --out results/phase_f3r_adaptive_validation_full.json
```

The recovery and pilot stages use default outputs
`results/phase_f3r_adaptive_recovery.json` and
`results/phase_f3r_adaptive_validation.json` respectively. Existing outputs
are refused, including incomplete ones; use a fresh suffix on rerun and
pass the matching `--recovery` path to validation. Recovery compares cold,
bounded lazy retention and proactive canonical prompt checkpoints at two
thresholds, with separate synchronized component attribution and actual
guarded wall-clock timing. All guards check exposed requests before committing
mixed, final-prefill and graph Q=1 tokens; Stage A is not used.

The 29-case pilot and optional 98-case full suite (current fixtures) test
conservative and look-ahead budgeting, raw controls, matching guarded controls,
public and seeded prompts, prefix-hit/miss pairs and eight consecutive hybrid
steps with a small requested budget. A 1024-token case is explicitly skipped
because the fixed 840-position cache cannot fit it. Timing includes checkpoint
construction, checks, repair and cleanup; KV audits occur outside timing.
The 128 MiB default is a reservation for retained reference KV, not a cap on
total transient GPU memory. No scheduler code or frozen submission changes.

### F.3R.5 — Tie-aware guard and block history reconstruction

The F.3R.4 pilot was exact on all 29 raw adaptive states, but the existing
all-tie guarded policies failed the performance gate. At the narrow margin
threshold all 12 adaptive repairs were on zero margins, none changed the
prediction, and sequential catch-up dominated repair time. Run
[phase_f_3r_tie_recovery.ipynb](phase_f_3r_tie_recovery.ipynb) on the pinned T4
before attempting the old 98-case full grid.

The notebook selects the complete matching adaptive recovery/pilot JSON
pair by hash and creates unique new result paths. The two stages are:

- `guards`: reproduce both fixed historical failures, also run actual
  adaptive dispatch from those states, then compare raw, all-tie,
  positive-tight-only, and two-stage tie guards over the original 29
  states plus seven held-out states from seeds 1931/2026. Exact-zero
  skipping and same-tainted-prefix Q=1 agreement are experimental;
  positive-tight and nonfinite predictions use serial reconstruction.
  Top-2 logits and oracle labels are collected in separate untimed audits.
- `blocks`: compare serial recovery against teacher-forced history blocks
  Q=2/4/8/16/all with a final Q=1. Test both finite/prefix-checked candidates
  and stricter fallback on ambiguous history/final predictions. Forced
  first and repeated repairs select only an exact faster candidate with
  an actual accepted block and independent serial audit. Evaluate it on
  historical and repair-heavy/held-out real trajectories. Block-shaped
  KV is never retained as an authoritative serial reference.

The stage outputs are `results/phase_f3r_tie_guards_*.json` and
`results/phase_f3r_tie_blocks_*.json`. For CLI execution, pass
`--prior-recovery`, `--prior-pilot`, a fresh stage-specific `--out`, and
`--guards` for the blocks stage. Timing includes the actual rechecks,
reconstruction and fallback cost; no additional trace/audit work is timed.
The primary adaptive policy is conservative, with the look-ahead variant
deferred to expanded validation. The predeclared fallback-only jitter
tolerance is 5 ms; hybrid-selected cases have zero tolerance. Neither
stage authorizes scheduler changes.

### F.3R.6 - Aligned adaptive-positive qualification

Run [phase_f_3r_qualify.ipynb](phase_f_3r_qualify.ipynb) next on the pinned T4.
It automatically selects the matching completed recovery, validation pilot,
and tie guard artifacts; one process writes a fresh
`results/phase_f3r_qualify_*.json`. It locks a seven-pair A/A noise calibration
on five fallback states before the four-arm 98-case full suite, compares
16-token-aligned vs legacy adaptive intermediate chunks, and mines new
serial-oracle tie-rich prompts from seeds 8128/314159/65537. Every mined target
must actually execute under exposure; positive-to-zero collapses, reverse
transitions, higher-ID winner flips and distinct ties are audited offline.
The guard remains positive-only with authoritative serial repair; no Q16,
two-stage or block recovery. An aligned intermediate chunk must not increase
prefill iterations; an irregular final chunk is allowed. Existing unaligned
intermediate snapshots fall back to separate execution.

Use `summary.checks`, `summary.failed_checks`, and
`summary.ready_for_scheduler_pilot` to decide the next step. Candidate and
guarded control must be exact in every trial, all coverage must be observed,
the calibrated fallback and strict hybrid latency gates must pass, and
median paired gain must be at least 15 ms. Any exposed comparable fast-zero
disagreement rejects the positive-only policy. No automatic promotion;
`scheduler_authorized` stays false. See [phase_f_plan.md](phase_f_plan.md) for
the Q=5 speculative verification integration contract.

### F.3R.7 - Accelerated reference recovery and tail-latency qualification

F.3R.6 passed numerical/coverage/alignment gates, but not the three latency
gates. Run [phase_f_3r_recovery_qualify.ipynb](phase_f_3r_recovery_qualify.ipynb)
next. It selects the complete qualification JSON and exactly matching prior
pilot, writes `results/phase_f3r_recovery_qualify_*.json`, and tests 41 unique
diagnostic cases. The positive-only threshold and alignment remain unchanged.
It compares serial, optimized canonical Q=1 (no intermediate prompt LM head,
deferred committed-history validation), block-all and strict block-all with
independent audits. Then it tests a minimum hybrid chunk of 16 and repeats
old timing failures with seven paired trials and the original locked A/A
band. The forced-exposure stress cases still must pass even if tiny-tail
dispatch falls back. Full confirmation runs only on a passing targeted
candidate; use `--target-only` to stop after diagnostics. Results report the
selected recovery, actual block acceptances/fallbacks, bitwise canonical KV
audit, both reproduction checks, timing violations and GO/NO-GO. No scheduler
or frozen baseline changes. See [phase_f_plan.md](phase_f_plan.md).

### F.4.1 - FIFO prefill opportunity audit and conditional scheduler gate

F.3R.7 is a NO-GO for synchronous hybrid integration: block-all saved 64.1%
of measured recovery work but all ten repair-heavy cases failed the decode-gap
gate. The D.4.3 cooldown baseline and submission remain unchanged.

Run [phase_f_4_1.ipynb](phase_f_4_1.ipynb) on the pinned T4. It starts with
F.4.1.0: standalone prefill curves (16/32/64/128/192/256, intermediate and
final, three KV contexts), Q1 and prefix-copy reserves, and a read-only
opportunity trace on Burst and Pressure. The audit runs no extra prefills.
The notebook writes `results/phase_f41_audit_*.json` and runs qualification
only if at least three active Burst pairs fit the baseline 256-token budget
(>=10% of active prefill iterations) and at least one passes the predicted
deadline. No early prefix restores on rejected candidates.

If warranted, `phase-f41-idle` and `phase-f41-budget` use at most two original,
separate prefill forwards per step, with immediate prefix publication,
unchanged FIFO admission and natural chunks, and a measured decode-gap guard.
Five A/A pairs per public workload lock the timing band, then the 11 strict
workloads, both workload families for seeds 8128/314159/65537, and a prefix
donor/slot-release fixture qualify complete token streams. Three paired
public trials evaluate >=5% Burst p95 TTFT gain with no material Pressure,
held-out or memory regression. See the unique
`results/phase_f41_qualify_*.json` for the research selection (never automatic
submission promotion). An opportunity-only or no-go result recommends
prefill-only packing capped at M<=256 (F.4.2) or adaptive budgeting (F.4.3).

CLI (fresh output paths):

```bash
python phase_f41_tools.py audit --out results/phase_f41_audit_run.json
python phase_f41_tools.py qualify --audit results/phase_f41_audit_run.json --out results/phase_f41_qualify_run.json
```

### F.4.2.0 / F.4.2.1 - Prefill-only packed execution probe

F.4.1's exact audit found fitting active FIFO pairs (4/30 Burst iterations,
across two trials), but none fit the estimated decode-gap deadline with two
standalone forwards. Run [phase_f_4_2.ipynb](phase_f_4_2.ipynb) next. It
selects the matching complete F.4.1 audit and writes a new
`results/phase_f42_probe_*.json`. The frozen D.4.3 scheduler stays unchanged.
Both the F.4.1 audit and F.4.2 probe use `public-oracle.json` as their
pinned-model canary, not the synthetic `adapter-canary.json` fixture.

- Discard one full baseline Burst warmup; time the actual step-17 Burst
  16+16+16 tail triple first with reconstructed 112/240/496-token prefix KV.
  Randomize the other five shapes and interleave seven matched trials for
  original separate, selected-logit separate and raw packed prefill.
- Use two or three prefill-only segments, no padding, no decode rows,
  M<=256. Per-layer SDPA and KV appends are request-isolated; published
  valid lengths advance only after the forward completes. Separately profile
  projection/MLP, segment SDPA/KV and LM head/gather with CUDA events (not
  included in the uninstrumented speed gate).
- Compare full greedy continuations against pristine serial oracles for
  all six shapes and 20 additional numerical trajectories (17 distinct
  mined requests, staged s0 M=240, consecutive and all-intermediate packed
  rounds). Require all 18 mined offsets and s0@15 (oracle token 11) under
  actual packed execution. The true cold snapshot is M=256 for s0+s1;
  the staged M=240 control has s1 already primed at offset 16. A separate
  untimed idle-start sequential bonus verifies s0 publishes the 16-token
  prefix before s1 restores it. Test later real b2 prefix donation.
- GO only if all controls and raw packed trajectories are exact with valid
  KV, coverage and timed endpoint parity, and M=48 saves >=55 ms paired
  median vs original separate with packed wall median <=50 ms. GO means
  permission to build the next isolated scheduler pilot, not promotion;
  a complete NO-GO recommends F.4.3 adaptive prefill budgeting.

CLI (fresh output path):

```bash
python phase_f42_probe.py --audit results/phase_f41_audit_<timestamp>.json --out results/phase_f42_probe_run.json
```

### F.4.3.0 - Standalone prefill expansion feasibility

F.4.2 passed its speed gate (M=48: 43.30 ms, paired gain 56.89 ms) but
failed full continuation exactness on `314159:x-83@1` and `314159:y-37@0`.
Leave D.4.3 frozen and run [phase_f_4_3.ipynb](phase_f_4_3.ipynb) next.
It selects the compatible exact F.4.1 audit and completed F.4.2 NO-GO,
using `public-oracle.json`, and writes a new `results/phase_f43_probe_*.json`.

- Audit historical FIFO release attribution: b1/b2 released slots for b8/b9;
  b5 released the slot for the actual p95 TTFT request b11 in both trials.
  Earlier slot turnover remains a hypothesis, not measured TTFT savings.
- Discard one complete Burst warmup; remeasure frozen Burst/Pressure three
  times each. Randomize 87 valid standalone curve points, time the original
  256+240 vs 496 merge for both b1/b2 on reconstructed 16-token prefixes,
  and measure fresh Q1 and prefix reserves. Microbench timings exclude
  prefix setup/publication and do not claim end-to-end savings.
- Profile the actual SDPA backend for matched C=128 cold/cached (0/16)
  intermediate/final paths. Record masks, causality, operator/kernel names
  and separately measured wall time; do not force a backend or change kernels.
- Complete all 22 full-budget numerical cases: two real merges, two cold
  256+256 vs 512 comparisons, s0, 17 distinct mined requests/18 offsets.
  The pristine oracle itself uses fixed 128-token chunks. Compare both
  baseline and changed standalone schedules, including 128+1 vs 129 and
  256+1 vs 257; retain prefix/KV/ownership checks.
- Decide strict feasibility from fresh Pressure gap budget and conservative
  measured p95 prefill/Q1/prefix reserves plus 5 ms safety. Report zero-age
  and historical-age predictions. A relaxed low-load budget is an explicit
  diagnostic scenario only (`--low-load-gap-ms`); no automatic authorization.
  Report paired prefill gains, memory deltas and optimistic cascade scenarios
  separately. A strict GO permits only an expansion-only scheduler pilot;
  numerical or insufficient-upside NO-GO pivots to F.5. No contraction,
  recovery, scheduler variant, or submission change is included in this run.

CLI (fresh output path):

```bash
python phase_f43_probe.py --audit results/phase_f41_audit_<timestamp>.json --prior results/phase_f42_probe_<timestamp>.json --canary public-oracle.json --out results/phase_f43_probe_run.json
```

### Phase F.5 — cold SDPA and selective logits

Run `phase_f_5.ipynb` on the pinned Colab T4. It finds compatible F.4.3
NO-GO evidence and tests s0 plus all mined tie targets **before** timing
the four cold SDPA arms, then runs conditional qualification. Both causal
candidate paths must preserve native GQA head grouping; the mask arm is
diagnostic only. A cold NO-GO independently qualifies `phase-f1-logits`
against frozen D.4.3. A cold GO additionally tests cold and combined variants.
No automatic production promotion or `submission.py` change.

Results: `results/phase_f5_probe_<timestamp>.json` and
`results/phase_f5_qualify_<timestamp>.json` (new paths, no overwrites).
To run by CLI:

```bash
python phase_f5_probe.py --prior results/phase_f43_probe_<timestamp>.json --out results/phase_f5_probe_run.json
python phase_f5_tools.py --probe results/phase_f5_probe_run.json --out results/phase_f5_qualify_run.json
```

Qualification discards full Burst/Pressure/cold warmups, locks five A/A
pairs per family before timing, requires all strict/tie/prefix/cold replays
to match their independent oracle, and keeps original chunk and verify
policies. Review outcome and raw results before promoting any candidate.

### Phase F.5R — requalification after noisy calibration

F.5.0 passed the standalone strict tie gate; F.5.2 stopped before any
candidate replay at unstable A/A. Run `phase_f_5_requalify.ipynb` on a T4
with `STAGE='numerical'` first. The saved full 19-workload correctness
checkpoint includes actual cold prefix donation/recipient lineage,
physical Q=5 exposed verification rows and Q=1 recheck deltas. Start a cool
or fresh T4 session and set `STAGE='benchmark'` to reuse that exact checkpoint.
The notebook selects matching pinned evidence; code/fixture/oracle changes
invalidate old numerical evidence rather than silently accepting it.

Per-replay read-only `nvidia-smi` snapshots are taken outside timing. Each
replay synchronizes and cools down for 1.5 s. The benchmark locks eight
alternating A/A pairs per family before two balanced four-arm cycles
(or alternating two-arm runs after fallback). It records median/p90/p95/max
noise, exactness, memory, Pressure gap, rechecks, and combined-vs-logits
incremental results. Missing GPU telemetry is explicit; snapshots do not
establish the actual clock during each kernel. No clock settings, scheduler,
guard, chunk cap, or production dispatch are changed.

```bash
python phase_f5_requalify.py --stage numerical --probe results/phase_f5_probe_<timestamp>.json --out results/phase_f5r_numerical_run.json
python phase_f5_requalify.py --stage benchmark --probe results/phase_f5_probe_<timestamp>.json --numerical results/phase_f5r_numerical_run.json --out results/phase_f5r_benchmark_run.json
```

Do not rerun F.5.0 or F.5R.1 solely to retry noisy benchmark timing; reuse
the exact compatible completed numerical checkpoint. Review the proposed
variant and raw observations before any production promotion.

### Phase F.5S - canonical cold chunking and selective logits

F.5R completed 76 numerical replays. The frozen D43 and selective-logits
arms shared two failures on seed 314159 (129/257-token cold prompts), while
both cold-SDPA arms introduced a seed-729 prefix-recipient failure. Cold
SDPA remains parked. Use `phase_f_5s.ipynb` in a pinned T4 session, first
with `STAGE='numerical'`. The optional three-replay probe confirms the
known tripwires without rerunning the parked backend or layerwise KV tracing.

`phase-f5s-canonical` and `phase-f5s-canonical-logits` preserve D43 decode,
speculation, admission and prefix publication. Only requests whose first
actual prefix lookup misses use absolute 128-token prefill boundaries for
the full prompt; cached requests retain the original two-tier budget. Both
variants must match the independent cap-128 oracle across the original 19
F.5R workloads plus both families for seeds 10007, 271828 and 104729 (25
workloads, 50 candidate replays). The runner verifies all old tie targets,
`s0@15`, `729:x-194@6`, and records held-out oracle margins <=0.03125,
actual prefix-hit tokens, chunk schedules and donor IDs on mismatches.
It also compares the two variants' complete generated-token arrays.

For `STAGE='benchmark'`, start a fresh/cool T4 session, keeping the same
sources and checkpoint on disk. The runner verifies the pinned runtime,
source, input, oracle, fixture and evidence digests and reads the serial
oracle arrays; **no serial oracle generation occurs in this stage**. Each
family has one discarded canonical warmup, then bounded cold-workload
thermal soak, eight alternating A/A pairs
and, only after stable calibration, eight adjacent AB/BA candidate pairs.
Eight D43 reference-only replays per family are balanced before/after the
paired candidates. D43 correctness or timing is reported separately and
does not override the canonical numerical/performance gate. The historical
comparison measures the real cost of canonical chunking (including extra
prefill calls, memory and latency); the incremental comparison isolates
selective logits. The F.5R bounded noise and >=5% primary-gain gates are
retained, with at least 6/8 positive pairs and no material gap, memory or
median Q1 recheck regression. No automatic promotion or submission change.

The first F.5S.4 timing run stopped at noisy A/A despite exact tokens.
The notebook now routes `STAGE='benchmark'` to `phase_f5s_benchmark.py`
(the original numerical runner and its source fingerprint remain unchanged).
The retry limits PyTorch intra/inter-op and OMP/MKL thread pools to one,
collects GC immediately before the measured-engine hook, disables automatic
GC through the measured replay, and restores its previous state even on
failure. It records paired host wall/process/main-thread CPU times, GC event
deltas, optional Linux cgroup CPU quota/throttling counters and process
context switches, plus the existing GPU snapshots. These observations do
not by themselves establish the cause of a slow replay. All snapshots, GC
collection, cooldown and checkpoint writes are outside the measured window.
After the three discarded full warmups, repeat the cold workload 2–8 times
until the last three post-replay temperatures are within 1°C. Missing
temperature or no plateau stops before A/A; the runner does not force
clocks, a particular temperature, or CPU affinity. A/A arms share the same
replay path and no JSON write separates paired arms. The original A/A and
promotion thresholds are unchanged. The timing harness has its own source
hash, separate from the numerical checkpoint.

```bash
python phase_f5s_probe.py --out results/phase_f5s_probe_run.json
python phase_f5s_qualify.py --stage numerical --out results/phase_f5s_numerical_run.json
python phase_f5s_benchmark.py --stage benchmark --numerical results/phase_f5s_numerical_run.json --out results/phase_f5s_benchmark_retry.json
```

Keep the numerical checkpoint when retrying noisy timing. A failed
canonical or logits numerical gate must be diagnosed before benchmarking;
canonical chunking is an empirical hypothesis, not a proof of universal
FP16 parity. Do not overwrite previous results.

### Phase F.6 - graph prefill + selective logits

Run [phase_f_6.ipynb](phase_f_6.ipynb) on the pinned T4 with `STAGE='all'`.
This is an opt-in end-to-end candidate (`phase-f6-graph-logits`), not another
host diagnostic. It preserves the F.5S canonical-cold schedule, original
SDPA mask/extent, selective final LM head and D.4.3 decoding/recovery. The
previous fixed-8/Q=5/848 verifier is intentionally not activated: it changes
the physical arithmetic shapes and was mixed/regressive in D.4's graph6/8
pilots. Normal verification remains eager; Q=1 remains graphed.

- Prewarm the exact observed `(old, chunk, final)` hot buckets for chunks
  128/240/256 from the validated F.5S trace (20 shapes in current evidence:
  11/16 Burst, 25/28 Pressure, 30/30 cold calls). Use one shared graph pool,
  dynamic device slot index, one layer of full-stride K/V staging and only
  append writes to the live slot. No padding, context rounding, lazy capture
  stall or request-ID dispatch. Uncaptured shapes use the selective eager path.
- Check exact K/V, first token, untouched neighbor/unused suffix and output
  ownership on alternate slots and randomly ordered shapes. Print synchronized
  wall/CUDA-event paired timings for the four requested context/chunk pairs.
  Then require all 25 full-continuation replays and 20 historical tie targets
  to match the previously verified F.5S serial references.
- After one full discarded replay for each variant/workload, collect eight
  balanced four-arm rounds per workload: frozen D.4.3, canonical F.5S, and
  the identical F.6 A/B arms. Always collect the comparison even if graph
  A/A is noisy. No promotion if exactness, A/A, coverage, 10% TTFT on both
  public workloads, Pressure tail gap, recovery, or +32 MiB memory guard fails.
  Cold must not regress beyond the measured band. Graph memory stays resident
  during interleaved controls; report raw peaks and subtract measured idle
  allocated bank bytes from reference peaks for the net comparison. Include
  reserved-but-unallocated bank overhead conservatively. Capture time/VRAM are
  reported separately from steady replay.

```bash
python -u phase_f6_prefill_probe.py --stage all --out results/phase_f6_all_run.json
# Optional split run; the second command reuses exact numerical evidence.
python -u phase_f6_prefill_probe.py --stage numerical --out results/phase_f6_numerical_run.json
python -u phase_f6_prefill_probe.py --stage benchmark --qualification results/phase_f6_numerical_run.json --out results/phase_f6_benchmark_run.json
```

F.6 uses the prior exact F.5S checkpoint without rebuilding serial oracles.
Its historical source verification excludes only the newly introduced
`src/execution/prefill_graph.py`, because the old F.5S fingerprint enumerates
all `src/**/*.py`. All prior source, fixture, environment and raw evidence
hashes must still match; F.6 separately pins its new sources. The old F.5S
validator remains unchanged (its full-tree validation will reject a checkpoint
made before the F.6 source was added). No existing JSON or submission is changed.

## Evaluation scope

The supplied pair is for practice. Official judging uses four private traces per benchmark family, with varied valid inputs and arrivals, with a scoring split of 70 numerical / 20 report / 10 live points. Read the evaluation envelope in the problem statement and aggregation rules in the scoring document. You do not need private fixtures to prepare a valid submission.

## Submit

Make your repository public before the submission deadline. Provide the GitHub URL and commit SHA as described in the event announcement. Include the hand-typed `report.pdf`, your raw `results/practice.json` measured on a Colab T4, and a documented command to rerun the experiment.

## References

- [Google Colab availability and usage limits](https://research.google.com/colaboratory/faq.html)
- [Pinned Qwen2.5-1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Pinned Qwen2.5-0.5B optional draft](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

## Phase F.10 experimental benchmark

Run **phase_f_10.ipynb** on a Tesla T4 using the saved F.5S/F.6/F.7/F.9
qualification JSON files in results/. The notebook checks the historical
hash chain and performs real-state qualification before a 96-replay
end-to-end comparison of D.4.3, F.9, and the selected F.10 candidate (A/B).
It chooses between medium/long extent coverage and coverage plus grouped
attention, reports actual held-out verification guard exposure, and
preserves the canonical 128-token oracle contract. No baseline is
automatically promoted.

Alternative CLI (unique output path required):

    python -u phase_f10_qualify.py --stage all --out results/phase_f10_all_run.json
    python -u phase_f10_qualify.py --stage numerical --out results/phase_f10_numerical_run.json
    python -u phase_f10_qualify.py --stage benchmark --qualification results/phase_f10_numerical_run.json --out results/phase_f10_benchmark_run.json

All commands discover compatible saved evidence automatically. Override
with --f5s, --f6, --f7 and --f9 as needed. Numerical/benchmark split avoids
regenerating oracles and allows timing on a fresh Colab session.

## Phase F.11 experimental benchmark

Run **phase_f_11.ipynb** on the pinned T4. It independently qualifies the
seven remaining large-prefill shapes and native-KV folded GQA for ordinary
Q1, then compares the best exact candidate with F.10 grouped and frozen
D.4.3 using 96 timed replays. No scheduler chunking, oracle, verification,
or Stage A behavior is changed. The benchmark records exactness, recovered
graph coverage, latency, A/A controls, and standalone memory.

    python -u phase_f11_qualify.py --stage all --out results/phase_f11_all_run.json
    python -u phase_f11_qualify.py --stage numerical --out results/phase_f11_numerical_run.json
    python -u phase_f11_qualify.py --stage benchmark --qualification results/phase_f11_numerical_run.json --out results/phase_f11_benchmark_run.json

The historical evidence chain is automatically validated; optionally
specify --f5s, --f6, --f7, --f9, and --f10. Never reuse an output path.

## Phase F.12: complete graph coverage and compact residency

Run **phase_f_12.ipynb** on the pinned T4. F.12 closes the nine archive-observed
eager misses while retaining F.11's exact prefill schedule, folded Q1 routes,
guarded verification, and frozen Stage A authority. Five additional prefill
graphs and four exact verification graphs are admitted only if real-state
matched probes preserve tokens, KV, margins, lengths and output ownership.
The five superseded F.10 graphs become metadata-only route entries. The
expected candidate inventory is 57 captured graphs (24 prefill, 30 verify,
3 folded Q1), versus 53 in F.11, excluding the unchanged frozen runtime.

The all-stage runner launches numerical qualification and benchmark in separate
processes, with three independent memory workers before timing. It retains 25
workload, 20 tie-offset and fixed verification-stress correctness gates, measures
full coverage on the three benchmark families, and compares D.4.3, F.11 and
identical candidate A/B arms in 96 timed replays. Existing A/A, memory and
absolute performance gates remain active. Incremental speedup is reported but
not required for this stability/coverage stage; nonregression vs F.11 is required.
No automatic promotion.

    python -u phase_f12_qualify.py --stage all --out results/phase_f12_all_run.json
    python -u phase_f12_qualify.py --stage numerical --out results/phase_f12_numerical_run.json
    python -u phase_f12_qualify.py --stage benchmark --qualification results/phase_f12_numerical_run.json --out results/phase_f12_benchmark_run.json

The compatible evidence chain is discovered automatically; --f11 can pin a
particular F.11 archive. Outputs are append-only by run name. The all-stage
run also writes a numerical checkpoint and three isolated memory worker JSONs.

## Final public milestone benchmark (before F.12 freeze)

Run final_benchmark.ipynb on Colab T4. It reproduces the historical milestones
from the serial FIFO baseline to qualified F.12 in a single public-only
comparison: exactly three measured replays per arm on Burst and Pressure.
The default 17 arms (102 timed replays) include two explicitly unpromoted
migration bridges, canonical-logits F.5S and first prefill graph F.6.
The notebook uses hash-verified F.12 evidence and independently captured
historical banks, fresh replay state, discarded warmups and exact public
token checks. No new oracle or stress experiments; no submission changes.

    python -u phase_final_benchmark.py --out results/final_public_benchmark_run.json

Optional --no-bridges narrows to 15 arms; --schedule rounds rotates independent
processes across trial rounds at the cost of repeated captures/model loads.
The default block schedule uses one worker per arm and reports descriptive
three-trial medians/min/max, not statistical significance or paired gains.
Read final_benchmark_cleanup.md for the active dependency and evidence
retention audit. Do not delete old src files before reviewing the freeze:
historical fingerprint validation includes several rejected experiment modules.
