# Phase F — Execution optimization on a single T4

The Phase E submission remains frozen at `phase-d43-cooldown` with Phase C
graph as the ablation. Phase F is an experimental route, not a replacement
submission. The same pinned FP16 Qwen2.5-1.5B checkpoint, CUDA/PyTorch and
Transformers configuration, replay-local cache rules and exactness contract
apply throughout. Do not modify model weights numerically or use oracle
outputs in the engine.

## F.0 — Profile first (implemented)

- Frozen D.4.3: fixed-8 Q=1 graph with four real decode rows; intermediate
  and final 256-token prefill with 128 existing KV positions; insertion
  of 16 prefix blocks.
- Time warmed-up operations using CUDA events **and** synchronized host
  wall time; rollback/reset metadata outside timing, use real computed KV.
- Separate eager operator attribution via PyTorch profiler: QKV, Gate/Up,
  output/down, LM head, SDPA, RMSNorm, RoPE and SwiGLU elementwise work.
  Q=1 eager is a diagnostic, not an attribution of captured graph kernels.
  If CUPTI profiling is unavailable, retain event and host times and mark
  attribution unavailable. Do not infer a percentage from kernel counts.
- F.5 go/no-go: the profiled selected elementwise contribution must exceed
  15% of relevant mixed-step wall time. The initial estimate is
  conservative because graph internals are not attributed; only proceed
  with measured evidence.

## F.1 — Selective logits, batched prefix copy, early commit (implemented)

| Variant | Selective final logits | Batched copy | Emit before copy |
| --- | --- | --- | --- |
| phase-d43-cooldown | no | no | no |
| phase-f1-logits | yes | no | no |
| phase-f1-prefix | no | yes | no |
| phase-f1-early-emit | no | no | yes |
| phase-f1-combined | yes | yes | yes |

Only final prefills use `logits_to_keep=1`; intermediate prefills retain
the existing no-head path. Verification retains every required query
logit. Prefix block allocation follows the same 16-token trie. A missing
edge implies a new contiguous suffix, permitting a strided view of the
source KV and two destination slice copies, without changing stored values.
Publish metadata after both copies are queued. The engine emits a final
prefill token before publishing the prefix, while commit_many still owns
the slot, including requests with output budget one.

Gate: all 11 cases exact, contract and telemetry checks. Three-trial
public comparison for exact variants; selected public winner also passes
three trials on all eight stress cases. The notebook uses a 3% noise
tolerance for either clock/makespan, requires a public primary improvement,
and otherwise keeps D.4.3. F.1 base selection is experimental only.

## F.2 — Weight layout fusion (implemented, parked)

Test QKV only, Gate/Up only and both, independently on the selected F.1
base (or D.4.3 if no F.1 candidate qualifies). Prepare once before any
graph capture. Pack weights along output rows, and pack the QKV biases.
Rebind existing linear parameters to contiguous row views of the packed
storage. The original modules and original unfused forward remain callable
for Stage B and independent parity checks. Fused forward supplies one
GEMM's row slices to the existing Qwen attention/MLP implementation.

Each variant runs in a separate process with a fresh target; a model
cannot switch fusion layout after graph capture. Compare unfused repacked
oracle tokens to a pristine oracle on every case before measuring the
fusion candidate. The captured Stage A Q=1 path uses the candidate's
projection layout; Stage B always uses the original separate projections.

Measure steady allocated weight-storage delta, repacking peak and actual
replay peak. Zero-copy views mean no duplicated persistent projection
weights, not a guarantee of no allocator or graph-workspace overhead.
Expect eager paths to benefit more than graph decode, but measure it.

Microbenchmark C=256/512 final and intermediate prefill, Q=1 graph and
eager Q=5 verification at B=1/2/4/8. Require median eager wall improvement
of at least 3% and no more than 3% median Q=1 graph regression. Candidates
that miss this screen do not advance. Passing candidates must repeat the
strict 11-case gate, public three-trial comparison and stress confirmation.

## F.3.1 + F.3.3 - Standalone hybrid drift and paired shape probe (implemented)

F.0-F.2 results: D.4.3 and F.1 logits had preceding ordinary prefill in
40/40 combined worst-gap traces, with no numerical rechecks in either
boundary step. F.1 logits passed the exactness gate and reduced memory,
but stress timing was inconclusive. Keep D.4.3 frozen and fold selective
logits into the hybrid experiment; no separate F.1.1. Park F.2 fusion:
no candidate met the 3% eager screen. Timing jitter and kernel selection
confound apparent small-batch wins. F.5 remains deferred.

Run `phase_f_3.ipynb` (or `python -u phase_f3_probe.py`) **before writing a
hybrid scheduler**. `src/execution/hybrid_executor.py` is a standalone
one-prefill packed forward, with pristine unfused weights and the existing
Qwen2 projection, norm, RoPE, MLP and HF SDPA operations. No model monkey
patch, no extra model, and no changes to the captured Q=1 graph.

- Pack decode tokens first, then one prefill segment; compare unpadded
  and padding to a multiple of eight (e.g. 260 -> 264). Alignment is an
  empirical optimization, not a guarantee of identical GEMM selection
  or accumulation. Pad embeddings are zero; pad rows never address KV,
  attend, produce logits or update logical lengths.
- Run packed RMSNorm/QKV/RoPE, exactly one batched decode SDPA plus one
  causal prefill SDPA per layer. Vectorized decode-KV scatter/gather
  (including non-contiguous slots), contiguous prefill-KV copy. Run
  packed O projection, post-attention norm and MLP; project compact 1D
  logit indices for all decode rows and only a final prefill endpoint.
  Commit cache lengths transactionally after success.
- Twenty distinct public prompts by default (15-20 supported), variable
  actual decode histories, intermediate/final chunks, empty/nonempty
  context, real shared-prefix donors, noncontiguous slots. Compare a
  pristine independent 128-token serial oracle and a separate Q=1 graph
  + selective prefill control. Restore identical initial valid KV for
  every branch. Record K/V max/mean absolute differences per layer for
  decode and prefill writes, first-token IDs/margins, prefix invariants
  and full autoregressive output budgets of all involved requests
  (including EOS as a regular token, per benchmark contract).
- Stage A branch: rollback only low-margin decode rows (m <= 0.125 or
  nonfinite), re-run batched Q=1 on initial KV, and test full continuation.
  Report raw/repaired exactness independently. Margin or agreement is
  an experimental resolution rule, not proof of oracle equivalence.
  No oracle IDs as inputs; no Stage B shortcut. Prefill-KV downstream
  mismatch or unresolved decode drift blocks that policy. If separate
  control diverges, diagnose the control first.
- Sweep all 32 mixed shapes: B_d=1/2/4/7, C=32/64/128/256, intermediate
  and final; both pad modes. Interleave ordinary full-logit prefill
  (D.4.3), selective prefill (F.1 logits), raw hybrid and hybrid with
  actual Stage A in one runtime; rotate/reverse order by repeat. Time
  synchronized CUDA events and host wall, excluding setup, warmup and
  state restore. Report raw and guarded paired median gains vs each
  control, samples, local agreement and peak VRAM (including diagnostic
  snapshots; incremental peak also reported).
- The go/no-go table requires completed canary, exact separate and hybrid
  full-budget evidence for the policy, finite KV/margins, local shape
  agreement, at least one full-budget case for the same B/C/final shape,
  and **>=15 ms paired median improvement vs selective control** including
  Stage A if needed. Uncovered shapes remain timing measurements, not
  authorized dispatch decisions. A completed negative result is valid.

## F.3R - Diagnose shape sensitivity, downstream repair and C=256 cliff (implemented, awaiting T4)

The completed F.3 probe was a numerical no-go. Both separate and hybrid
were 19/20 full-budget exact; both failed `s0` at offset 15 (11 -> 323),
in different contexts. Hybrid prefill itself was 20/20 exact. A knife-edge
FP16 margin is a hypothesis, not a finding until the pristine margin is
measured. C=128's zero rechecks in the old timing sample do not show a
lower population recheck rate. Do not infer that padded and unpadded tensor
values are identical solely from identical reported error maxima. Preserve
the historical code/results, but all F.3R runs are unpadded.

1. **F.3R.1 + F.3R.2b:** run `phase_f_3r.ipynb` diagnosis first, or
   `python -u phase_f3r.py --stage diagnose`. Compare ordinary and selective
   128 vs 64+64 prefill with Q1 continuation, pristine 128-chunk serial
   oracle, and the historical hybrid prefill/decode contexts. Trace top-two
   IDs/logits/margins at every `s0` output, with per-layer appended KV errors
   only while prior outputs match. Oracle tokens are used for comparison only.
   Profile C=256 against C=128 and matched standalone/separate controls
   with CUDA events, context 0/128, contiguous/non-contiguous slots, and
   PyTorch operator/kernel evidence when available. Current masks are bool,
   not float; verify backend and copy/GEMM costs rather than assume fallback.
   Instrumented timings are diagnostic only. Check the measured cliff before
   choosing a targeted implementation change; no speculative C=256 fix.
2. **F.3R.2:** standalone experimental hybrid-taint flag; partition-taint
   also covers noncanonical split-control prefill. On later Q1 steps test
   raw, downstream thresholds <=0.0625 and <=0.125, and Stage A plus
   downstream <=0.125. Reuse the existing serial reference rebuild for a
   single affected request before token commit, compare all prior committed
   history, overwrite the full retained slot, clear taint and release the
   temporary dynamic cache. A prior emitted disagreement is irreparable and
   blocks the policy. Low margins are a heuristic, not an exactness proof;
   record actual trigger rate, repair wall time, changes and unresolved cases.
3. **F.3R.3:** after reviewing diagnosis explicitly enable validation in the
   notebook (`python -u phase_f3r.py --stage validate --repeats 5`). Require
   matching complete diagnosis/fingerprints; sweep B=1..7, C=32/64/128/256,
   final/intermediate, with real prompts, repeated consecutive hybrid steps,
   plus both historical failure contexts. Evaluate full outputs independently
   for raw/guarded separate controls and hybrid policies. Matched timing
   sweep holds decode IDs, histories, slots and valid KV bitwise fixed across
   chunks. Report paired raw gains, measured margin overhead, empirical
   downstream repair rate and amortized overhead per mixed step (not a tail
   latency promise). A policy needs exact control and hybrid full budgets,
   finite state/margins, unchanged hybrid prefixes, no unresolved cases,
   consecutive hybrid evidence, covered shape and >=15 ms estimated net
   gain. A completed negative result is valid. No dispatch or submission
   change is performed by F.3R.

Output files: `results/phase_f3r_diagnosis.json`,
`results/phase_f3r_validation.json` and notebook CSVs. The fast diagnostic
and longer validation are separate runs so no full sweep is wasted before
reviewing numerical and profiling evidence.

### F.3R.2 regression pilot + F.3R.2c packed GEMM boundary (implemented, awaiting T4)

The F.3R diagnosis completed: `s0@15` is an exact FP16 tie (24.21875
for both tokens); the failing paths separate it by 0.015625. At B=4,
C=256 with 128 existing KV positions, `aten::mm` rose from 20.16 to
33.95 ms, and the profiler observed different Turing GEMM kernels; the
SDPA backend was efficient attention in both paths. This motivates a
targeted row-budget experiment, not a proven hardware cutoff.

Run `phase_f_3r_next.ipynb` on the pinned T4, using the completed matching
diagnosis JSON. The notebook has two stages:

- `python -u phase_f3r_next.py --stage regressions`: reproduce both
  original raw failures, test raw, one-shot downstream 0.015625/0.0625/0.125,
  and Stage A + downstream 0.125 against separate and hybrid full budgets.
  For each failed one-shot threshold, compare a persistent-monitor variant
  in both contexts; retain its authoritative serial cache for incremental
  catch-up until request completion. Report repair events, costs, exactness
  and diagnostic memory. The original F.3R guard remains unchanged.
- `python -u phase_f3r_next.py --stage boundary --repeats 5`: use the
  same original decode/prefill snapshot for B=1..7 and valid M around 256,
  with C=256 as a baseline. Interleave shapes/arms, profile representative
  B=1/4/7, record kernel names, paired timing and memory. M=264 and 288
  are not valid unpadded shapes under the current one-prefill cap and are
  explicitly listed as skipped. Compare separate-256, hybrid-256,
  hybrid-cap256 (`C=min(remaining,256-B)`) and hybrid-128 on the same
  actual prompt completion, accounting for residual 1..7 tokens and
  progress of decode requests; use both final-256 and longer remaining
  prompt contexts. Independently test exact full outputs with raw and all
  regression-passing policies, including capped and uncapped controls.
  On capped numerical failure, also run the same capped prefill partition
  with separate execution to distinguish partition sensitivity from hybrid
  batching; this diagnostic never forgives a mismatch.

Pilot screening requires >=15 ms paired raw gain over same-C separate,
improvement over the uncapped mixed step, no prompt completion regression
against either separate or uncapped, exact control and capped full outputs,
finite KV, prefix invariants, and a policy that passed both regressions.
These are **not** scheduler dispatch criteria. Even a pilot pass requires
an updated F.3R.3 full gate covering actual capped shapes and guard cost,
then the separate 11-workload scheduler gate. No automatic promotion.
Results: `results/phase_f3r_regressions.json`, `results/phase_f3r_boundary.json`.

## F.3R.4 - Tail-aware hybrid dispatch and efficient recovery (implemented, awaiting T4)

- Preserve the pinned 256 packed-row boundary where it does not increase
  the number of required prefill iterations. Compare conservative budgeting
  (`ceil(R/(256-B)) <= ceil(R/256)`) against a look-ahead rule allowing a
  capped step now if the remaining normal-sized steps fit the original budget.
  Both fall back to selective separate execution when an extra step would be
  required; reevaluate using the actual active batch every step.
- Independently reproduce the historical raw drift-05 and drift-12 failures
  from the diagnosis; record the previous boundary's regression hash match
  without trusting overwritten/incomplete regression files.
- Compare cold serial rebuild, bounded lazy reference retention and proactive
  reference-shaped prompt checkpoints at 0.015625 and 0.0625. All three monitor
  the same persistent exposed rows, including mixed and final-prefill decisions
  before commit, and reject already-emitted prefix disagreement. References
  are built only by the pinned unfused runtime, never from oracle IDs or
  potentially tainted static KV. The 128 MiB reference reservation uses the
  entire future token budget and is released on request finish or trajectory
  cleanup; transient GPU workspace is measured separately. Forced repeat
  repairs demonstrate reuse/catch-up independently of threshold selection.
- Profile reference prefill, history catch-up, reference Q=1 and static KV
  restoration in untimed audit runs. Unprofiled timing trials use matched
  cache snapshots, rotated order, full output budgets and include all guard
  costs, proactive checkpoint construction, reference cleanup, and emission
  gaps. Compare actual wall-clock totals, not expected cost from trigger rates.
- Run the 29-case pilot before the optional 98-case expanded suite (counts for
  current fixtures). The full matrix covers B=1..7 and remaining tokens
  128/249/252/255/256/257/512/640/768, plus original boundary anchors, true
  prefix hit/miss pairs, and 64-token stress lanes for eight consecutive
  mixed steps. The 1024 shape is explicitly excluded by the fixed cache.
  Keep public requests unchanged and use existing seeded fixtures for
  diversity. Raw controls: separate, uncapped, capped, fixed 128 and both
  adaptive modes. For each pilot-passing threshold compare matching guarded
  separate, uncapped, conservative and look-ahead trajectories.
- Gate: every timed and audited case must be oracle-exact, finite and coherent
  with no unresolved decisions, as must its matching guarded separate
  control. Require actual hybrid coverage, full-suite eight-step stress
  coverage, non-regressing full prompt/trajectory and worst emission-gap
  latencies against raw and guarded separate, and median full-trajectory
  raw-baseline gain >=15 ms. Guarded uncapped completion is reported as a
  comparator, not a required bound (it may be numerically unsafe or require
  a fallback); final-step latency and decode progress remain separate signals.
  The gap is a trajectory proxy, not scheduler replay ITL or TTFT.
  As before, a pass permits only an opt-in scheduler pilot, not promotion.

Run `phase_f_3r_adaptive.ipynb` or `phase_f3r_adaptive.py --stage recovery`
then `--stage validation --suite pilot`; full is opt-in. New atomic results
under `results/phase_f3r_adaptive_*.json` refuse overwrites and match diagnosis,
boundary, recovery, input, canary and environment fingerprints.

## F.3R.5 - Tie-aware guards and accelerated history reconstruction (implemented, awaiting T4)

F.3R.4 confirmed the adaptive budget (29/29 raw exact, 16 hybrid-selected
cases all faster), but all four guarded variants failed the latency gate.
The narrow adaptive threshold triggered 12 zero-margin repairs and changed
no prediction; history catch-up accounted for 86% of attributed repair time.
The original drift-12 shape had only 135 packed rows, so the cap is not a
numerical guarantee.

- Re-run both historical fixed paths and actual adaptive dispatch, plus the
  same 29 pilot states and seven held-out seeded contexts (1931/2026).
  Audit fast and oracle top-two logits at each exposure; label comparisons
  only when committed prefixes match. Compare all-tie, positive-tight
  (experimental zero skip), and two-stage tie recheck policies at 0.015625.
  Use an independent dynamic Q=1 forward over a private copy of the tainted
  prefix, not a claim of reference correctness. Runtime never sees oracle
  output. Reject a blanket zero shortcut if any comparable raw exposed
  zero-margin error is observed. Raw and matching guarded separate controls
  remain in the matched timing trials.
- Compare canonical prompt prefill plus causal teacher-forced history replay
  Q=2/4/8/16/all, followed by final Q=1. Verify all replayed committed
  predictions and finite candidate KV, and fall back to serial on disagreement;
  also test a strict variant that falls back on ambiguity. Block-shaped KV
  is approximate, never retained as authoritative. Independently audit
  accepted repair predictions and KV against serial reconstruction without
  affecting runtime decisions. Charge candidate attempt + fallback time.
- Force first repairs at offsets 15 and 27, and repeated repairs at 8/15/23;
  short-list the fastest exact block strategy with actual accepted blocks,
  then use it on historical trajectories, prior repair-heavy contexts and
  held-out states. Keep lazy retained reference for authoritative fallback.
- Numerical gates require every timed/audited output exact, matched controls,
  valid finite KV and no unresolved committed-prefix disagreement. A
  predeclared <=5 ms tolerance covers separate-fallback timing jitter only.
  Report both total-population and hybrid-selected paired gains, guard work,
  and prompt/trajectory/worst emission-gap latency. If neither targeted
  experiment succeeds, stop rather than run the expensive full grid.
  If successful, expand to the full matrix and held-out workloads before
  even an opt-in scheduler pilot. Production scheduler remains unchanged.

Run `phase_f_3r_tie_recovery.ipynb` or use `phase_f3r_tie_recovery.py --stage guards`
and then `--stage blocks` with matching prior evidence paths and new result paths.

## F.3R.6 - Qualification of aligned adaptive-positive

Run `phase_f_3r_qualify.ipynb` once on the same pinned T4 environment with the
complete hash-matched F.3R.4 recovery/pilot and F.3R.5 guard artifacts. A new
timestamped `results/phase_f3r_qualify_*.json` is written atomically after each
case; an interrupted run cannot qualify. No scheduler code is changed.

- **F.3R.6.3 (first):** seven paired Separate-positive A/A trials on
  `anchor-007`, `heldout-7`, `anchor-001`, `grid-021`, and `prefix-hit-029`.
  Lock per-metric fallback noise before benchmarking: the floor is 5 ms,
  and the empirical nearest-rank p95 of case-level absolute paired median
  differences above that floor is normalized to the A/A baseline. The cap
  is 1.5%; crossing it makes calibration unstable/no-go. Also report raw
  per-trial absolute p95. Require identical tokens, dispatch and guard counts.
  The calibrated band applies only to actual all-separate trajectories;
  hybrid-selected trajectories retain zero regression tolerance.
- **F.3R.6.1:** reproduce both historical mismatches and compare aligned vs
  unaligned adaptive-positive on three known hybrid contexts. Freeze the
  aligned policy *before* the four-arm full sweep. For a mixed intermediate
  chunk, floor `min(requested, 256 - B_d)` to a multiple of 16, insist on an
  aligned starting cache length and avoid increasing the prefill step count.
  A final chunk can be irregular. For an already unaligned diagnostic
  snapshot or a chunk that would add an iteration, choose separate; record
  the reason. This changes the historical drift-12 adaptive 249+135 to
  240+144 if its decode cohort remains active. Evaluate it, do not assume
  that changing numerical partitions is safe. The 98-case suite retains
  exactly separate-raw, separate-positive, adaptive-raw, adaptive-positive.
- **F.3R.6.2:** independent seeds 8128, 314159, 65537. Scan pristine serial
  oracle margins at every output offset on every capacity-feasible fixture;
  use all prompts with a margin in [0, 0.03125] unmodified, as the prefill
  request in a mixed final chunk, and compare the full trajectory. Audit
  actual target exposure, including first output and later Q=1 rows. Require
  mined targets on at least two seeds and exposure of at least one tiny
  positive higher-ID winner. Compare only identical committed prefixes;
  retain positive-to-zero and zero-to-positive transitions, both token IDs,
  same-pair higher-ID-to-lower-ID tie flips, and distinct (request, offset)
  zero ties per trajectory and per seed. These deliberately enriched
  trajectories are not representative of production frequency.

The `ready_for_scheduler_pilot` flag requires all planned evidence, both
historical reproductions with guarded exactness, 100% adaptive-positive and
separate-positive token exactness (all timed and audited trials), finite
KV/invariants, actual aligned execution, all seven batch sizes/eight-step
consecutive lanes, genuine mixed prefix-hit coverage, stress target exposure,
no exposed comparable fast-zero disagreement, stable A/A and non-regression
vs both raw and guarded separate for full latency, prompt completion and worst
decode gap. Median matched full-trajectory gain vs separate-raw must be at
least 15 ms on the 98 cases. Stress latency is reported independently because
it is deliberately enriched for rare repairs. Raw arms are diagnostic and can
reproduce historical drift; they are never promoted. No Q16/block or two-stage
recovery is enabled. A zero flip is a no-go: measure distinct ties per full
replay before considering an exposed all-margin guard or separately qualifying
block-all. A pass is evidence for an opt-in pilot, not scheduler authorization.

## F.3R.7 - Accelerated reference recovery and tail-latency qualification

The completed F.3R.6 T4 run (2026-12-29) achieved 98/98 guarded regular
cases and 17/17 independent stress cases. Raw adaptive was exact on only
15/17 stress cases; both real flips had a fast margin of 0.015625. Preserve
the positive-only exposed guard and 16-token alignment. The 11 full-suite
repairs cost about 4.33 seconds of cumulative per-case median guard work;
history catch-up accounts for 73% of audited repair component time. Full
median gain was only 0.94 ms, despite 17.01 ms raw. Three performance gates
failed, so do not integrate the scheduler yet.

Run `phase_f_3r_recovery_qualify.ipynb` on the pinned T4, or use
`phase_f3r_recovery_qualify.py --qualify <complete F.3R.6 JSON> --prior-pilot
<hash-matched pilot JSON> --out results/phase_f3r_recovery_qualify_<run>.json`.
The runner recreates the exact prior full and stress plans, rechecks mined
oracle labels offline, uses the prior calibration digest and immutable 5 ms /
empirical-ratio band, and saves results after each case. There are 41 unique
targeted cases (2 historical, 10 repair-heavy, 17 held-out, 7 fallback
timing failures, 5 hybrid/no-repair timing failures). Eight small-tail stress
contexts are also paired again for the tail ablation. All historical and the
two held-out raw failures must reproduce.

- **Authoritative optimized reference:** retain canonical 128-token prompt
  chunks, skip only unused intermediate LM-head projections, preserve the
  final full-logits shape, and replay committed history using one Q=1 forward
  per token with one host read for validation. Never commit any new token or
  copy rebuilt KV if a previously committed token disagrees. Audit every
  optimized repair against the original canonical serial reconstruction;
  require matching output, prefix, finite and bitwise-equal final KV. Reuse
  genuinely canonical checkpoints if present. No proactive all-row shadow.
- **Block-all experimental candidates:** compare existing block-all and
  conservative strict block-all (history/final ambiguity falls back to serial).
  Keep Q16 excluded. Every accepted block needs independent serial audit;
  approximate KV remains exposed and is never an authoritative reference.
  Keep the previous exact reference rather than discarding it. Timed trials
  must match audited repair identities, decisions and fallback reasons.
- **Recovery selection:** require exactness across both historical states,
  all ten heavy cases and all 17 forced-exposure stress trajectories, actual
  use of the optimization, lower summed measured median guard work, and
  positive median paired gain vs the current serial recovery on heavy cases.
  Select by greatest measured saved guard work, not by estimated latency.
- **Tiny-tail policy:** compare selected recovery with and without a minimum
  hybrid chunk of 16 on the 12 original timing-failure cases (seven matched
  trials) and the eight small final-chunk stress cases. Only select a cutoff
  on exact measured execution with fewer timing gate failures and an actual
  dispatch change. Keep the independent forced-exposure stress lane as a
  separate correctness gate even if a policy selects separate execution.

Do not expand the original timing bands or change the guard threshold after
seeing outcomes. The targeted gate requires all recovery, numerical, coverage,
and original fallback/strict hybrid performance checks, including an actual
accelerated recovery. Only then run the final 98 cases with the frozen
candidate and two separate controls (unless `--target-only` was specified).
The final median paired gain remains at least 15 ms, actual batch/consecutive
and prefix-hit hybrid coverage must pass, and no latency gates may fail.
If targeted or full confirmation fails, this is a bounded NO-GO: retain the
proven baseline rather than retune the guard or run another blind chunk sweep.
`scheduler_authorized` stays false even on success; only a fully passing
confirmation permits a later opt-in scheduler pilot.

## F.3.2 + F.3.4 - Scheduler integration (only after successful F.3R.7)

The first opt-in policy will be `phase-f3-adaptive-positive`. Freeze the
qualified dispatch and serial-rebuild guard (0 < m <= 0.015625) rather than
retuning on the 11-workload gate. Never draft during a hybrid step. On
decode-only speculative steps preserve D.4.3's existing verify-only
`m <= 0.125` ambiguity rollback to Q=1; apply the exposed positive guard to
ordinary Q=1 outputs and to any resolved Q=1 output before commitment. Track
`exposed_speculative_verify_rows` and `exposed_serial_repairs` separately.
If speculative verification of exposed requests adds repairs or fails
exactness, explicitly disable drafting for these requests and re-run the gate.
Compare with `phase-d43-cooldown` on the strict 11 workloads and three-trial
Burst/Pressure benchmarks before promotion. Prefix publication and slot
ownership remain required scheduler-specific checks.

Do not wire the experimental executor into `src/phase_f.py` or the frozen
submission until the probe shows numerical feasibility and a useful
crossover. Keep D.4.3 decode-only speculation, cooldown and Q=1 graph
fallback. Integrate for one already-admitted prefill segment only, with
a shape-aware dispatch table and no drafts in mixed batches. Final
prefill emission and prefix insertion must preserve slot ownership;
a new readmission waits for the following step if the mixed budget is
consumed. If earlier KV is affected, Q=1 alone cannot repair it: rebuild
coherent reference state or reject the candidate. Compare D.4.3 cooldown,
F.1 logits and hybrid interleaved in one pristine runtime, fresh replay
state per trial. Pilot public Burst/Pressure and seeds 729/42, then strict
11-workload gate and three trials for public plus seeds 729/42/1931/2026.
Target Pressure worst gap below 85 ms without Burst or stress regression.

## F.4.1 - FIFO multi-request prefill budgeting (implemented; T4 gate pending)

F.3R.7 is a bounded NO-GO: block-all reduced measured repair work by 64.1%
but all ten repair-heavy cases failed the worst-gap gate. Do not integrate
hybrid or add an async-repair scheduler. The frozen base remains
`phase-d43-cooldown`. Run `phase_f_4_1.ipynb` next.

- **F.4.1.0:** profile separate intermediate/final prefill C=16/32/64/128/192/256
  at three contexts, Q1 graph and prefix-copy reserves. Audit ordinary D.4.3
  execution (no extra segment) on two Burst/Pressure trials. Count admitted
  FIFO pair fits with active/idle budgets 256/512, fresh-prefix-enabled fits,
  and predicted decode-deadline rejections separately. Waiting requests
  without slots are not dispatch candidates.
- **F.4.1a/b:** opt-in `phase-f41-idle` (structural control) and
  `phase-f41-budget` (active-decode candidate) retain the existing standalone
  executor, original natural per-request chunk rule, and D.4.3 verify-only
  guard, cooldown, admission and deferral. Execute at most two FIFO segments;
  never truncate segment two to the unused budget. Publish completed prefix
  blocks through the original path before planning segment two. The remaining
  step budget is fixed at prefill-phase entry; if a new stream begins, its
  presence changes the next request's natural cap and invokes deadline
  protection. No extra segment on speculative/recheck steps. Use read-only
  prefix planning until the second request is actually selected.
- **Deadline:** oldest active emission age + conservative measured standalone
  prefill wall estimate + Q1 reserve + prefix-copy reserve + 5 ms safety margin.
  Budget is the freshly measured baseline Pressure p95 worst gap. Fail closed
  for unknown emission age or unmeasured active second shapes.
- **Qualification:** at least 3 fitting active Burst pairs and 10% of active
  prefill iterations across audit trials, and at least one predicted feasible
  pair to proceed by default. Five matched baseline A/A pairs on each public
  workload lock the 5 ms / capped 1.5% timing band before candidate trials.
  Strict 11 workloads plus both families from 8128, 314159, 65537 (all 18
  previously mined oracle offsets) and prefix donor/release fixture. Three
  interleaved public trials, one per held-out correctness workload; compare
  TTFT, Pressure worst gap, makespan and peak VRAM (32 MiB allowance).
  Require complete exactness, actual active Burst packing, >=5% paired
  median Burst p95 TTFT gain, and no measured material regression. Idle-only
  is not a promotion candidate. Selection is reported, not auto-submitted.

## F.4.2.0 / F.4.2.1 - Prefill-only packed probe (completed; numerical NO-GO)

F.4.1 exact audit selected F.4.2: four fitting active Burst pairs over
two replays (13.33%) and four Pressure pairs, zero estimated deadline-feasible
active pairs. The two Burst pairs overlap (b8+b9, b9+b10). At step 17,
three admitted 16-token tails with cached lengths 112/240/496 yield M=48;
b11 is still waiting and is excluded. The first baseline Burst replay
was materially slower than subsequent identical-path replays, so discard
one full replay and warm each shape before pairing. Test the trace triple
first; randomize remaining shapes and arm order.

Implement the standalone prefill-only ragged executor, bounded M<=256
with at most three distinct owned unfinished slots, no padding or active
decode rows. Preserve per-request positions and independent SDPA masks,
append only the requested KV suffix, and publish valid lengths only after
successful execution. No scheduler changes, recovery, or speculative
verification in the probe. Reconstruct actual prefix KV using prior trace
prefills and block publication for Burst tail pair/triple and Pressure
s1+s2; other shape states are explicitly staged diagnostics. Compare the
original and selected-logit separate paths against packed endpoint logits
from identical snapshots. The separate third-bucket CUDA-event profile
includes projection/MLP, segment SDPA/KV and LM head/gather plus diagnostic
host scope times; never use instrumented times for the gain gate.

The six timing shapes are M=48/32/80/224/240/256. Numerical qualification
adds 17 distinct mined targets (18 offsets), s0 staged M=240, consecutive
packed rounds and all-intermediate packing. Full ordinary Q1 continuation
uses only actual model outputs. s0@15 must remain serial token 11 in
the mixed and staged M=240 and cold M=256 cases. A true cold snapshot
for s0+s1 is 128+128, not 128+112; the latter is a staged s1-offset-16
diagnostic, not a fresh simultaneous prefix hit. Verify the actual
sequential idle-start prefix lookup separately and test a future b2
recipient after packed publication.

Run `phase_f_4_2.ipynb` / `phase_f42_probe.py`. Gate: complete, all
trajectories exact, finite/isolated KV with ownership invariants, all
targets actually packed, timed endpoint parity, triple paired median
gain >=55 ms vs original separate and wall median <=50 ms. No recovery
or threshold retuning on failure. GO permits only a later F.4.2.2
scheduler pilot; no automatic authorization/promotion. Complete NO-GO
pivots to F.4.3.

## F.4.3.0 - Standalone expansion feasibility (implemented; T4 pending)

F.4.2 is closed: the 48-row Burst triple passed both speed conditions,
but `314159:x-83@1` and `314159:y-37@0` failed full continuation exactness.
No F.4.2.2 integration or recovery. Preserve frozen D.4.3.

Run `phase_f_4_3.ipynb` / `phase_f43_probe.py` using the matching audit
and F.4.2 NO-GO fingerprints. Historical FIFO audit shows b1 and b2 free
slots for b8 and b9, b3 for b10, and b5 for b11 (actual p95 TTFT) in both
trials. Do not count earlier slot release as a proven end-to-end benefit.
Prior Pressure had no >=256 chunks at B_d<=2. Discard a full Burst warmup,
then collect three fresh baseline-only Burst/Pressure trials and remeasure
Q1/prefix p95 reserves. Interleave matched 256+240 vs 496 final forwards
from reconstructed 16-token trace prefixes b1/b2, including full output
budgets and independent 128-chunk oracle. Randomize standalone curve
128..512 with capacity-bounded contexts/final flags (87 points). Profile
the actual SDPA op/backend and mask/causal arguments at C=128 context
0/16 for intermediate/final, not forced backends; compare uninstrumented
wall times separately. Probe 22 full trajectories incl. two cold 512
merges, s0, 17 tie requests (18 frozen offsets), controls and alternatives.

Gate on complete evidence, exact full continuations, prefix integrity,
actual changed schedules, positive paired savings and a plausible 5% Burst
upside scenario. The fresh Pressure budget is global by default. Report
zero-age and historical prefill-entry age estimates; if strict expansion
fails but upside exists, report the minimum needed low-load gap and require
explicit review before allowing a relaxed experimental policy. Optional
`--low-load-gap-ms` is diagnostic only. No hardcoded cohort IDs in future
dispatch. Memory deltas are diagnostic; the 32 MiB full-replay gate remains.
On strict GO implement **only** a final-tail `phase-f43-expand` pilot,
requalify full 11 workloads + tie seeds + prefix fixtures, and five A/A pairs
per public workload before paired benchmarking. No contraction in pass one.
If numerical or performance gate fails, pivot to F.5, investigating the
cold/context=0 SDPA anomaly first. Probe results never authorize submission.

## F.5 - Cold SDPA / independent selective logits qualification

F.4.3 is a numerical NO-GO; preserve `phase-d43-cooldown` and its exact
chunk/prefix/verification boundaries. `phase_f_5.ipynb` runs F.5.0 and then
the appropriate F.5.1/2 branch. The probe requires the completed F.4.3 NO-GO
and pinned oracle/runtime provenance.

- Front-load s0@15 and the 18 mined offsets (18 distinct requests, 19
  total offsets), using the pristine 128-token serial oracle schedule and
  identical first cold chunks. Track full continuations, finite KV, slot
  ownership, per-layer KV drift and actual exposure. Cold Q=1 is unchanged.
- Compare original native GQA, grouped expand-reshape, repeat-interleave
  causal, and repeat-interleave explicit bool mask. Expanding 2 KV heads
  into a flat 12-head tensor may allocate; record actual storage aliasing.
  Never expand the persistent cache. Time matched randomized paired cold
  intermediate/final forwards for all seven C values (16 to 512), after
  discarded full Burst and Pressure warmups and per-shape warmups. Record
  wall, CUDA, incremental peak and output parity. Profile all 4 arms at
  C=128/512, both forms, with unfiltered top ten self CPU/device ops.
- Only a causal arm with all 19 offsets/full outputs exact, original math
  and candidate memory-efficient dispatch verified, full timing coverage,
  endpoint parity and >=7 ms median paired C=128 gain on both forms may
  enter four-way replay qualification. Mask is diagnostic only. No
  recovery or changed baseline is allowed if either candidate fails.
- Independently qualify selective logits even after a completed cold
  NO-GO. A cold GO compares frozen D.4.3, logits, cold-SDPA, combined;
  NO-GO compares only D.4.3 and logits. The runner uses opt-in factories
  (`src/phase_f5.py`), leaving all default dispatch alone. Probe numerical
  coverage is not a substitute for actual scheduler replay exactness.
- Fresh oracle for the original 11 cases, both families at all 3 tie
  seeds, prefix-boundary fixture, and a deterministic cold/no-prefix Burst
  fixture (unique first blocks, identical lengths/arrivals/budgets).
  Discard full replay warmup for Burst, Pressure and cold, then lock five
  baseline A/A pairs per family. Reject unstable calibration; require 3
  randomized paired trials per public/cold family, strict full token
  equality, no regression outside the locked noise band, >=5% primary
  improvement above noise, and <=32 MiB peak memory increase. Held-out
  single-trial timings retain the prior 3% material regression ceiling
  as a minimum allowance; correctness remains strict. Check actual cold
  exposure and one LM-head row per final prefill where appropriate.
- Write new `results/phase_f5_probe_*.json` and `results/phase_f5_qualify_*.json`.
  A probe or qualification pass never changes `submission.py` automatically.

### F.5R — separate numerical checkpoint and cooled crossover

F.5.0 passed all 19 targeted offsets, selecting `cold-expand-causal`.
F.5.2 stopped at noisy A/A (no candidate replays). The GEMM/verification
timing swings are consistent with runtime clock/power variability, not proof
of a specific throttle mechanism. Do not repeat the standalone probe.

- `phase_f_5_requalify.ipynb` defaults to `STAGE='numerical'`. Run all 19
  workloads once per shortlisted variant (76 replays for the current probe).
  Preserve the original 256/512 scheduler caps, speculation and guards.
  Observe actual prefix block publication/restoration and carry conservative
  cold-donor lineage through descendants. Record per-request cold chunks,
  final/intermediate histogram, exposed physical Q=5 verification rows,
  exposed Q=1 rechecks, recipient mismatches and per-workload recheck deltas.
  Audit only the numerical replay engine, never the timed benchmark engine.
- Save oracle arrays, frozen-target audit (including s0), full raw replay
  data, code/input/canary/probe hashes, fixture digest and evidence digest.
  A new benchmark session checks the completed report and pristine canary;
  it does not repeat the 76 replays. If either cold-containing arm is
  inexact, park both and independently qualify logits. If the incumbent
  baseline is inexact on any strict workload, block promotion and report it
  separately. If only logits is inexact but both cold-containing arms are
  exact, compare cold alone; combined cannot be promoted without the logits
  incremental comparator.
- Before/after each measured replay (including numerical, warmup and A/A),
  query `nvidia-smi` SM/memory clocks, power, temperature, utilization and
  free VRAM. Synchronize and sleep 1.5 seconds after every replay. Snapshot
  readings are diagnostic and may be missing or idle; no forced clock,
  temperature or power changes are performed.
- Restart/cool the session, set `STAGE='benchmark'`, warm all three families
  with a discarded full frozen replay, then lock eight alternating A/A
  pairs per family. Report median signed bias, median absolute difference,
  linearly interpolated p90 and p95, and max. Require bias and typical
  difference <= max(5 ms,1.5% baseline), p90 <= max(10 ms,5% baseline), and
  cap the regression band at max(5 ms,1.5% baseline). No outlier deletion or
  automatic tolerance expansion; unstable calibration ends this session.
- Benchmark eight paired rounds per family in two complete four-arm
  Williams/Latin-square cycles (AB/BA if two variants). Require exact
  tokens in every timed replay, a >=5% primary paired median gain above the
  locked band and positive gain in >=6/8 pairs, no median regression beyond
  the band, no Pressure worst-trial gap increase beyond the band, <=32 MiB
  peak VRAM increase, and no median Q1 recheck-count inflation for cold
  variants. Compare combined directly against logits: a primary incremental
  gain above the same locked band with no regressions must justify the extra
  complexity. Report recommendation only, never auto-promote.
- New immutable result paths: `results/phase_f5r_numerical_*.json` and
  `results/phase_f5r_benchmark_*.json`. Failed timing can be rerun in another
  T4 session without repeating the independent correctness gate.

### F.5S - establish a correctness baseline before further operator work

F.5R found repeated `314159:x-83@1` and `314159:y-37@0` failures in D43
and logits, and a separate `729:x-194@6` failure in both cold-SDPA variants
after prefix restoration. Park cold SDPA, no new recovery or speculation
policy. Canonical math and canonical math + selective logits are opt-in
experiments; do not change the frozen D43/submission path.

- F.5S.1: `phase_f5s_probe.py` runs three actual scheduler replays to check
  `[128,1]`, `[128,128,1]`, and the original math donor/16-token restore
  respectively. Keep full target continuation and actual cache provenance;
  historical cold failures remain evidence, not re-executed arms.
- F.5S.2: classify the request once after the initial prefix lookup. For a
  miss, limit the next chunk to the absolute 128-token oracle schedule
  using `min(remaining, baseline_cap, 128 - offset % 128)`. For a hit, keep
  the baseline cap; preserve the flag until final prefill. Publish completed
  blocks before first-token emission, unchanged D43 cooldown/verify-only
  Q1/serial guard, no request-specific exceptions. A cached request can
  still drift; this scoped policy must earn qualification empirically.
- F.5S.3: the 19 F.5R workloads plus 6 workload/seed combinations at
  `10007, 271828, 104729` (50 replays). Check all 20 pinned offsets, log
  fresh held-out oracle margins <=0.03125 including exact zeros, check full
  continuation parity and zero selective-logits divergence, audit actual
  prefill caps/offset continuity, published/restored blocks and LM-head
  accounting. All mismatches include realized prefix hits and chunk history.
  No benchmark if either candidate is inexact. Save a hash-pinned numerical
  checkpoint with oracle arrays.
- F.5S.4: fresh/cool T4, load verified checkpoint without invoking any
  serial oracle, even the canary. One discarded canonical full warmup per
  family then 8 A/A pairs per family, with unchanged F.5R noise bounds;
  8 AB/BA paired canonical vs canonical-logits trials per family, 8 D43
  runs per family balanced outside the pairs for historical reference.
  Per-replay GPU snapshots and 1.5 s cooldown. Strict timing exactness,
  >=5% primary median gain above noise, >=6/8 positive pairs, Pressure gap
  tail and memory/recheck nonregression. Report paired historical differences
  separately, including actual cold-no-prefix extra prefill forwards; the
  anticipated 450–520 ms tax is a hypothesis, not an acceptance threshold.
- F.5S.4 retry: the first A/A calibration failed (cold makespan paired
  p90 difference 401.37 ms vs 150.79 ms bound). Host-sensitive counters
  point to launch/CPU variability but do not prove the precise cause.
  Use the benchmark-only `phase_f5s_benchmark.py` from the same notebook;
  do not change the hash-pinned numerical runner, rebuild the oracle, or
  relax calibration. Set OMP/MKL and PyTorch intra/inter-op threads to one
  before loading the pinned model. After measured-engine construction,
  collect GC outside timing, suppress automatic GC, then restore the
  prior state on every exit. Record wall, process and main-thread CPU
  times, GC collections, optional Linux cgroup CPU throttling/quota and
  context-switch counters for both arms. No JSON checkpoint I/O between
  adjacent A/A or candidate arms. After one full discarded warmup per
  family, require three consecutive cold-workload post-replay temperature
  samples within 1°C (2–8 additional warmups, no forced temperature).
  Missing thermal data, unstable soak, invalid host controls or noisy A/A
  block candidate timing. Preserve all previous result JSONs.
- Outputs: `results/phase_f5s_probe_*.json`, `phase_f5s_numerical_*.json`,
  `phase_f5s_benchmark_*.json`. No automatic promotion. If numerical passes
  but latency tax is excessive, review the strict oracle contract before
  introducing another optimization or recovery mechanism.

### Further F.5 operator work (after F.5S)

- Compile selected RMSNorm / RoPE / SwiGLU only if F.0 shows greater than
  15% of mixed wall time. Keep cuBLAS GEMMs and PyTorch SDPA on Turing;
  no custom Triton matmul/FlashAttention rewrite. Check compilation and
  graph compatibility, warmup/compilation cost, steady memory and exactness.

### F.6 - end-to-end CUDA Graph candidate

F.5S is numerically exact over 25 workloads, but both timing attempts stopped
at A/A. Skip affinity and isolated selective-logit benchmarking. The F.6
candidate combines selective final logits and fixed-exact-shape prefill CUDA
Graphs with the verified canonical cold boundary policy. It pre-captures every
observed 128/240/256 shape in the compatible F.5S numerical traces (currently
20 keys). Each captures the pinned original Qwen forward with the natural
mask/backend and exact context extent. Per-layer reusable B=1 staging preserves
the eager KV strides; the device slot index reads/writes the authoritative
live cache, appending only the current chunk. Shared graph pool scratch is
serially reused, and the final token is cloned before later graph launches.
Unseen/rare shapes fall back to eager, never change chunk size, or trigger
capture while a request is on the critical path. No pooling of live requests.

- Q5 audit: frozen D43 sets `graph_min_batch=None`; old B8/Q5/full-848
  verifier was explicitly evaluated in D.3/D.4 and its physical padding/extent
  differs from eager, with mixed timing in D.4. Do not silently enable it as a
  zero-drift optimization. Keep existing verify guard, scheduler and Q1 graph.
- F.6.1 exactness: matched-state eager versus graph KV/token comparisons on
  two slots in shuffled shape order, four requested context/chunk timing groups,
  all 25 complete replays and explicit 20 tie-target/direct/donor graph exposure.
  Capture failure or any numerical mismatch stops qualification. Reuse the
  hash-verified F.5S oracle; no new oracle generation or recovery policy.
- F.6.2 performance: 8 Williams-balanced rounds for each of Burst, Pressure,
  cold-no-prefix, with D43, F5S canonical and two identical graph-logits arms.
  The latter form A/A during candidate testing so a noisy calibration cannot
  prevent performance evidence collection again. Per-round gains use the two
  candidate-arm mean; both must win in at least 6/8 rounds for a primary target.
  Require all outputs exact, stable candidate A/A, at least 10% (15% stretch)
  p95 TTFT over D43 on both public workloads, nonregressing makespan/cold/gap,
  no canonical recovery inflation, and +32 MiB net memory budget. Report both
  raw and bank-corrected reference peaks, reserved slack, and capture startup.
- Run `phase_f_6.ipynb`, stage `all` by default. Separately run `numerical` and
  `benchmark` using the hash-pinned F.6 checkpoint if another timing session is
  needed. No F.6 data modifies frozen D43, older results, or `submission.py`.

## Reproduce on T4

Historical F.0-F.2 runs: `phase_f_1.ipynb`, then `phase_f_2.ipynb`.
F.3 and F.3R notebooks are retained as experimental evidence, not qualified
scheduler paths. F.4.1 audit is complete with a separate-forward NO-GO.
F.4.2 and F.4.3 are complete with numerical NO-GOs. F.5.0 passed, but its
qualification stopped before candidates at noisy A/A. F.5R numerical
qualification exposed the baseline and cold-SDPA mismatches. F.5S exactness
passed, but the host-controlled benchmark remained noisy. F.6 passed its
numerical gate but did not qualify for promotion. The next run is
`phase_f_7.ipynb` (selective capture and budgeted scheduling benchmark).
All outputs use `results/phase_f*`; no Phase D/E raw results are replaced.
The runner isolates model layouts in separate workers (model load and
warmup outside timing), so very small performance differences should
also be checked with reversed run order or a repeat session. No report
generation or submission promotion is part of Phase F.

### F.7 — Selective graph execution and conservative two-segment scheduling

F.6 passed 25/25 workloads and all 20 historical tie targets, with 20/20
bitwise graph shape checks. The measured benefit was concentrated in the
128-token shapes (roughly 4–10 ms per call on the four timed keys); the
sampled 240/256 shapes did not save wall time. F.6 did not qualify for
promotion (including cold-workload regression and inconclusive A/A).
The next execution work therefore avoids large graph shapes rather than
extending the full bank blindly.

- **F.7.0:** derive 128-token and short final 16/112-token candidates from
  the validated F.6 execution traces (currently 17 keys). Test whole-slot
  bitwise KV, final token, neighbor slot, unused suffix and output ownership,
  in two shuffled passes. Time three or more matched eager/graph pairs per
  key. Retain only exact keys whose median gain is at least 3 ms and at
  least two-thirds of pairs win. Release the exploratory pool and capture
  only selected keys. Unselected shapes use ordinary selective eager
  prefill; no lazy capture. Batched prefix publication uses the existing
  F.1 implementation and is requalified in combination.
- **F.7.1:** phase-f7-selective-graph is the one-segment control;
  phase-f7-budgeted may run one additional standalone forward when the
  first unfinished FIFO request is either the same canonical-cold request
  (two consecutive 128-token chunks) or another request whose natural
  final chunk and the first final chunk are both at most 128 tokens.
  Both must have measured selected graph keys. No packing, padding,
  changed chunk boundaries, extra admission, speculative verification or
  recheck collision. Plan the second prefix lookup only after segment 1
  publishes; the planning peek never changes prefix cache telemetry.
- Active-stream guard uses 95 ms, a Q1 reserve of max(35 ms, observed
  completed-event p90), 4 ms safety and 2 ms prefix allowance, plus a
  conservative charge for pending first work, prefix restore and the
  second shape's measured p90. It is a prediction, not a real-time
  guarantee. Event queries do not synchronize the scheduler. CUDA-event
  timing around Q1/prefill excludes prior queued operations but still
  includes gaps between launches within the measured interval.
- **F.7.2:** both variants must pass all 25 full workloads and 20 tie
  targets, with actual chunk continuity, graph dispatch, prefix lineage,
  FIFO pair order, event counts and scheduling invariants checked.
  Verify the F.5S and F.6 proofs and source hashes without fresh oracle
  computation. Historical selectors remain unchanged; the F.7 selector
  excludes only its three newly added src files from historical hashes.
- **F.7.3:** compare frozen D43, original full-bank F6, selective F7 and
  budgeted F7 A/B (identical) in 8 rounds for each of Burst, Pressure and
  cold-no-prefix (120 timed replays). Discard warmups, retain both banks
  throughout the timed arms, log raw/corrected peaks and reserved slack.
  Compare paired performance even with noisy A/A, but promotion review
  requires exactness, A/A stability, >=10% gains in **Burst p95 TTFT and
  Pressure p95 worst gap**, no regression of other metrics against D43/F6
  or selective F7, no extra recovery relative to F6, observed pairs and
  the +32 MiB conservative memory allowance. No automatic promotion.
- Run phase_f_7.ipynb with STAGE='all'. For a clean timing-only rerun,
  set STAGE='benchmark' and supply the valid F.7 numerical/all JSON.
  The runner saves incremental evidence to a new results/phase_f7_*.json.
  If exactness fails, the benchmark is intentionally blocked rather than
  measuring an unqualified scheduler.


### F.8 - Direct-slot prefill CUDA Graph execution

F.7 selective is the experimental base (25/25 exact workloads, 20/20 tie
targets, all 17 short/128 shapes exact, and 120/120 benchmark replays exact).
F.7 budgeted is parked: two accepted pairs in the numerical matrix; one
extra Pressure recheck canceled its saved decode call. F.7 selective showed
12.98% paired Burst TTFT gain versus frozen D43, but only 3.35% Pressure
worst-gap gain and a structural cold/no-prefix regression.

- Implement exact per-slot capture for the three large prefill shapes
  implicated by F.7 Pressure gaps: (528,240,final), (16,256,intermediate),
  (384,256,intermediate). Capture all eight physical slots (24 graphs max).
  Use eager B=1 direct live-cache writes and views instead of dynamic
  index-select staging and index-copy write-back. No request-specific
  dispatch, altered chunk boundaries, packed projections or recovery.
- Compare matched eager/dynamic/direct states, validate every captured slot
  (whole K/V, suffix, neighbor isolation, logical length, token, output
  lifetime), and collect six balanced triplets per shape. Select exact
  shapes with >=3 ms median paired gain and >=2/3 positive pairs; report
  whether the critical 528+240 shape saves >=6 ms. If all exact shapes miss
  the 3 ms gate, benchmark only the best exact shape as an explicitly
  exploratory candidate; never promote it. If none is exact, stop.
- Recapture selected keys with the existing short F.7 bank's shared graph
  pool and stream. Keep the short graph path unchanged and eager fallback
  for unobserved shapes. Verify the F.5S -> F.6 -> F.7 evidence chain; the
  historical F.7 probe script discrepancy is logged separately and only
  its historical plan is reused. All runtime/source, fixture and oracle
  hashes are validated. Run 25 workloads and 20 explicit tie targets on
  the new combined bank; report actual direct exposure and prefix donors.
- Standalone VRAM sweep: D43 with no prefill bank, F.7 with just the short
  bank, F.8 with the combined bank, fresh replay per workload and cleaned
  allocator before each. Compare real standalone allocated and reserved
  peak deltas independently (+32 MiB each); capture/device-free snapshots
  remain diagnostic, not fabricated peak measurements.
- End-to-end: discard one warmup per arm/workload, 8 Williams-balanced
  rounds across D43, F.7 selective, F.8 A and F.8 B (identical, A/A);
  96 timed replays. Keep the shared short/direct bank resident throughout
  timing. Report paired gains even if A/A fails; require exactness,
  >=10% Burst p95 TTFT and Pressure p95 worst-gap gains over D43, clear
  incremental Pressure gain over F.7, nonregression including cold,
  no recovery inflation, standalone memory and stable A/A for review.
  Q1 graph layout/extent changes are deferred unless direct-slot gains
  prove inadequate; no automatic promotion or modification to submission.
- Run phase_f_8.ipynb with STAGE='all'. Numerical-only writes a reusable
  proof; benchmark-only requires a compatible F.8 proof. Output is a new
  results/phase_f8_*.json (prior evidence unchanged).


### F.9 - Decode-side graph optimization

F.8 completed 96/96 exact timed replays, 25/25 numerical workloads and
24/24 direct-slot checks, but its only selected shape saved about 1-2 ms
per call on clean trajectories, Pressure missed the 10% gate, and the
cold canonical chunking tax remained. Park direct-slot prefill and keep
F.7 Selective as experimental reference, D.4.3 as frozen baseline.

- F.9.0 trace the three real F.7-style replays, including actual arrival
  steps, Q1 positions and exact eager verification (B,Q,extent,layout).
  Use 128/256/512 attention extent buckets and the original 840 graph
  fallback, retaining physical eight-slot GEMM/scatter. Capture at most
  20 exact verification shapes, ranked by observed recurring calls and
  round-robin workload coverage. B=1 includes physical slot, B>1 uses
  the existing Q>1 indexed write / index-select layout. No extra padding,
  no changing proposal logic, no graph capture inside timed execution.
- F.9.1 compare paired reference and candidate calls on real live KV
  states using the recorded arrival steps (not wall-clock arrivals during
  probe work). Restore all KV and request tokens outside timing, verify
  bitwise KV, host token IDs, exact verification margins, lengths and
  owned output lifetime; Q1 excludes only the frozen unreachable dummy
  position. Require positive lower-quartile gain, >=1 ms median Q1 or
  >=3 ms verification, positive CUDA-event gain and 75% wins. If no
  profitable exact shape exists, benchmark the best bitwise-exact shape
  as exploratory-only. Never select a drifting shape.
- F.9.2 qualify decode-only, verification-only and combined (combined
  only if both independent arms pass), 25 workloads and 20 tie offsets.
  Stage A remains on the frozen full-extent Q1 graph; acceptance/rollback,
  cooldown, prefill, prefix publication and serial recovery unchanged.
  A legacy eager_verify counter denotes eager-shaped calls including
  exact graph substitutions, with explicit f9_actual_eager_verify and
  f9_verify_graph counters splitting actual execution. Record tie
  exposure and committed offsets; no exposure or incomplete selected
  shape coverage blocks promotion, even when timing is collected.
- F.9.3 release the entire exploratory/qualification shared graph pool,
  recapture only the chosen variant, measure standalone allocated and
  reserved VRAM versus frozen and F.7 independently (+32 MiB each).
  Run 96 interleaved timed replays, 8 balanced four-arm rounds per Burst,
  Pressure, cold/no-prefix: frozen, F.7 selective, chosen F.9 A/B.
  Require >=10% Burst p95 TTFT and Pressure p95 worst-gap gains over
  frozen, incremental Pressure gain over F.7 exceeding A/A band and 3 ms,
  nonregression including cold, no extra recovery, exactness, exposure,
  VRAM and A/A stability for promotion review. Report raw comparisons
  even when these gates fail. No automatic baseline or submission changes.
- Run phase_f_9.ipynb STAGE='all'. Output automatically uses a unique
  results/phase_f9_*.json per execution. STAGE='numerical' produces
  reusable proof; STAGE='benchmark' requires matching F.9 qualification.
  F.7 proof and source hashes are validated independently; the archived
  F.7 probe-driver-only mismatch is logged, F.8 isn't a numerical baseline.

## F.10 — extended decode graph coverage and grouped attention (implemented)

F.9 combined is the best experimental makespan candidate, not promoted: it
produced 8/8 makespan wins vs F.7 for all three workloads, but Pressure gap,
cold canonical chunking tax, A/A timing and verification tie exposure were
not qualified. No further prefill-packing or recovery machinery is enabled.

- F.10.1 adds 544/576 competing medium extents (select at most one) and 800
  for long attention. Preserve older F.9 bucket ranges and the 840 fallback.
  Replay matched real states from the F.9 admission trace. Include the seven
  missing short verification keys and at most three real guard-stress keys.
- F.10.2 group only mixed short (<=256) and long (577–800) attention rows.
  Four observed group-size signatures cover the 23 Pressure long decode
  calls. Full B=8 projection, MLP and LM head shapes remain unchanged.
  Slice native KV before GQA expansion, gather dynamic physical rows,
  run the original HF SDPA interface per group, scatter attention results.
  Dummy writes are confined to 839. Stage A remains on the frozen Q1 graph.
- F.10.3 matched state gates: exact token IDs, all live KV, ownership,
  logical lengths, and actual verification margins; >=1 ms median Q1
  improvement or >=3 ms verification, positive p25 and CUDA event gains,
  >=75% wins. Grouped is measured against selected uniform coverage.
  No inexact or exploratory-only graphs are used in the candidate.
- F.10.4 mine actual Stage A boundary decisions from three pinned archived
  stress replays, including the independent held-out 104729 seed. Re-run
  their full continuations with exact verify graphs even when the graph is
  test-only because of insufficient speed. Production promotion separately
  requires selected graph exposure on a matching held-out guarded decision.
  Both coverage-only and grouped variants must match 25 independent oracle
  trajectories and all 20 historical ties; log recovery changes across
  the whole matrix. No new serial oracle generation.
- F.10.5 after selection, measure standalone allocated/reserved peaks
  against frozen and F.9, +32 MiB cap. Benchmark 96 replays (8 balanced
  rounds x 4 arms x 3 workloads): D.4.3, F.9, selected F.10 A/B.
  Targets: >=10% Burst p95 TTFT, >=15% Burst makespan, >=10% Pressure
  makespan and worst gap, >=85% ordinary Q1 graph coverage, cold
  nonregression, no extra recovery, exactness, timing stability and memory.
  No automatic promotion or edits to D.4.3/F.9. Report exploratory timing
  against the references even if promotion gates fail.

Run phase_f_10.ipynb on the pinned T4. STAGE='all' creates a fresh
results/phase_f10_all_<timestamp>.json. Split numerical and benchmark
stages are supported via a hash-pinned F.10 qualification file. F.10
validates the original F.5S->F.6->F.7->F.9 chain, excluding only the three
new F.10 source files from the older full-tree manifest. Historical
validators themselves remain unchanged, so run them on their own phase
checkout rather than the expanded F.10 tree.

## Phase F.11: large-prefill graphs and folded native GQA

F.10 is the experimental reference, not a promoted baseline. Its archived
25-workload gate is exact, but the 528+240 final prefill dominates Pressure
tail gaps. Seven eager large shapes account for 10 Burst and 20 Pressure
calls. Its six decode route signatures account for 101 ordinary Q1 calls;
only two use the full 840 fallback.

- Capture the seven exact large prefill shapes with the existing dynamic-slot,
  single-layer staging implementation, preserving chunks, selective logits,
  SDPA backend and prefix publication. Probe against the actual eager
  selective path. Use >=8 paired trials for (528,240,final) and allow that
  critical shape to qualify on a >=2 ms p90 gain with nonnegative median
  and bounded p25/event regression. Other shapes require >=1 ms median,
  positive p25/event gain, and >=75% paired wins.
- Fold Q1 query heads from [B,Hq,1,D] to [B,Hkv,Hq/Hkv,D] before repeat_kv.
  Use the same native K/V, explicit noncausal position mask, scale and
  physical B=8 projections. Test 256/544 uniform and 800 uniform versus
  grouped folded variants on the actual F.10 route. No Q>1 or Stage A
  changes. The layout may change FP16 reduction order: exact KV and
  token comparison, not mathematical equivalence, determines eligibility.
- Probe the three fixed archived family traces; admit only qualifying
  shapes/routes. Independently run prefill-only, folded-only and combined
  variants if available over all 25 workloads, 20 pinned tie offsets, and
  three fixed verification-stress continuations. No extra recovery.
  Select the highest estimated trace-weighted gain among fully passing
  variants. Failed candidates never enter a timed comparison.
- Standalone peak allocated/reserved measurements against both references,
  then full discarded warmups. Eight balanced rounds x four arms
  (D.4.3/F.10/candidate A/B) x three families. Gates: exactness,
  A/A stability, incremental makespan win, +32 MiB cap, >=98% optimized
  Q1 coverage, >=18% Burst and >=15% Pressure makespan improvement against
  D.4.3, >=10% Burst TTFT and Pressure worst-gap reduction, Pressure
  worst gap <=85 ms, no cold makespan regression against D.4.3.
  Cold TTFT vs D.4.3 is reported but is not a promotion requirement (the
  canonical chunking tax is contractual); cold TTFT vs F.10 remains gated.
  No automatic promotion.

Run phase_f_11.ipynb on T4. It auto-resolves the archived F.5S/F.6/F.7/F.9/F.10
chain and writes a unique results/phase_f11_<stage>_<timestamp>.json. All
prior sources and oracles are kept byte-identical. For split runs use
--stage numerical then --stage benchmark --qualification <completed JSON>.

## F.12 — graph coverage closure and compact bank (implementation)

F.11 combined is the numerical and performance reference, not yet promoted:
its saved result has 25/25 exact workloads and 96 exact timed replays, but
fails the A/A stability gate. Avoid additional math or scheduling exploration.

- Derive five uncovered prefill shapes (16,240,final), (16,256,intermediate),
  (272,240,final), (272,256,intermediate), (528,240,final) and four uncovered
  verification shapes (7,5,785,gather), (8,5,535,gather), (8,5,539,gather),
  (8,5,783,gather) from the actual F.11 missed-dispatch inventory. Require
  historical exact probes and bounded median wall/event regression (1 ms);
  fresh matched-state probes must be exact, including the two independently
  observed Pressure states at verify extent 783. Current per-shape timing is
  diagnostic; full end-to-end nonregression and A/A determine viability.
- Keep the six folded route signatures and all selected folded graphs, but
  retire the two redundant uniform and three grouped F.10 GPU captures.
  Metadata stubs fail closed if dispatched. Capture 24 prefills, 30 exact
  verifies and three folded Q1 graphs, all on the shared pool; keep the
  existing frozen 840 Stage A and ordinary uncovered route fallback. Rare
  unseen prefill and verify shapes still run eager. Expected family graph
  coverage is 74/74 prefill, 28/28 verify and 101/101 ordinary Q1, subject to
  validation on the fresh replay. Do not change chunks, guards or oracle.
- Require the inherited 25 workload/20 tie-offset gate, all selected captures
  exercised, zero additional repairs, same original three fixed stress
  trajectories, and 100% main-family coverage. Failed numerical candidates
  never enter timing. Run three independent memory worker processes for
  D.4.3/F.11/F.12: preserve the +32 MiB allocator peak cap, report global
  device-free deltas before/after capture and teardown separately. Timing
  uses the common compact bank with restricted F.11 dispatch views; standalone
  F.11 memory uses its original physical graph inventory.
- Fresh timing process, discarded warmups, eight balanced rounds of four
  arms over Burst, Pressure and cold/no-prefix (96 timed replays). Require
  unchanged numerical, A/A, absolute gain and worst-gap targets, full graph
  coverage and nonregression against F.11. A clear incremental makespan win
  is diagnostic only: this stage closes coverage to improve reproducibility.
  Retain the cold-TTFT exception against frozen only; disclose memory deltas.
  Do not promote automatically, even if all gates pass.

Run phase_f_12.ipynb, STAGE='all'; the all runner separates numerical proof,
isolated residency and benchmark into distinct processes. Split numerical and
benchmark with a hash-validated --qualification if needed. Each execution gets
a fresh output path. Historical evidence and prior execution files are not edited.
