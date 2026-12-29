"""Dependency-free FIFO prefill audit, deadline and qualification policy."""
from math import ceil, isfinite
from statistics import median

CHUNKS = (16, 32, 64, 128, 192, 256)
def contexts_for(chunk):
    return (0, 128, 832-chunk)
STRESS_SEEDS = (8128, 314159, 65537)
# Frozen 18 mined oracle offsets from F.3R.6 (including its two raw flips).
# Used only by the offline benchmark, never by scheduling.
TIE_TARGETS = {
    8128: (("x-860",0,7343),("y-20",4,315),("z-208",0,7424),("z-208",1,279),("z-266",1,16)),
    314159: (("x-9",0,11),("x-83",1,220),("x-231",4,220),("x-453",0,275),
             ("x-786",0,8),("y-37",0,8),("z-150",0,198),("z-266",1,16)),
    65537: (("x-305",0,1790),("x-453",0,77),("y-20",19,323),("y-37",0,287),("z-266",1,16)),
}
AUDIT = "phase-f41-audit"
IDLE = "phase-f41-idle"
BUDGET = "phase-f41-budget"
VARIANTS = (IDLE, BUDGET)
MIN_OPPORTUNITY_FRACTION = .10
MIN_OPPORTUNITIES = 3
SAFETY_MS = 5.
FLOOR_MS = 5.
MAX_NOISE_RATIO = .015
METRICS = ("p95_ttft_ms", "p95_worst_gap_ms", "makespan_ms")


def peek_prefix(cache, prompt_ids):
    """Read-only equivalent of baseline match; no telemetry or restoration."""
    if cache is None:
        return 0
    parent = -1
    bs = cache.block_size
    for i in range((len(prompt_ids)-1)//bs):
        block = cache.children.get((parent, tuple(prompt_ids[i*bs:(i+1)*bs])))
        if block is None:
            return i*bs
        parent = block
    return ((len(prompt_ids)-1)//bs)*bs


def plan_chunk(request, cap, prefix_cache):
    hit = peek_prefix(prefix_cache, request.prompt_ids) if request.prefill_offset == 0 else 0
    old = request.prefill_offset or hit
    remaining = len(request.prompt_ids)-old
    assert remaining > 0
    chunk = min(cap, remaining)
    return dict(request_id=request.request_id, original_offset=request.prefill_offset,
                prefix_hit=hit, old_length=old, chunk=chunk, final=chunk == remaining)


def percentile(values, p=.95):
    return sorted(values)[ceil(p*len(values))-1] if values else None


def estimated_prefill_ms(curve, plan):
    """Conservative bucket envelope of measured wall samples, never extrapolate.

    Context affects attention time. Use all measured contexts and all smaller
    query buckets up to the next bucket, rather than assuming linear scaling.
    """
    c = plan["chunk"]
    if c <= 0 or c > CHUNKS[-1]:
        return None
    bucket = next(q for q in CHUNKS if q >= c)
    rows = [r for r in curve["prefill"] if r["final"] == plan["final"] and r["chunk"] <= bucket]
    if { (r["chunk"], r["context"]) for r in rows } != {
            (q, k) for q in CHUNKS if q <= bucket for k in contexts_for(q)}:
        return None
    # No promise for context beyond the supported benchmark envelope.
    if plan["old_length"] > max(contexts_for(bucket)):
        return None
    values = [r["wall_p95_ms"] for r in rows]
    return max(values) if all(isfinite(v) and v > 0 for v in values) else None


def decide_second(*, variant, active_at_start, first, second, step_budget,
                  active_now, speculative, recheck, oldest_age_ms, curve,
                  gap_budget_ms):
    """One additional FIFO segment, with no splitting or unmeasured override."""
    if second is None:
        return "no_second", None
    if first["request_id"] == second["request_id"]:
        return "first_unfinished", None
    if first["chunk"]+second["chunk"] > step_budget:
        return "token_budget", None
    if speculative or recheck:
        return "speculative_or_recheck", None
    if variant == IDLE and active_at_start:
        return "idle_only", None
    if active_now == 0:
        return "allow", None
    if oldest_age_ms is None or not isfinite(oldest_age_ms) or oldest_age_ms < 0:
        return "unknown_emit_age", None
    estimated = estimated_prefill_ms(curve, second)
    reserve = curve.get("q1_reserve_ms")
    if estimated is None or reserve is None or not isfinite(reserve) or reserve <= 0:
        return "unprofiled_shape", None
    prefix = curve.get("prefix_reserve_ms")
    if prefix is None or not isfinite(prefix) or prefix < 0:
        return "unprofiled_shape", None
    predicted = oldest_age_ms + estimated + reserve + prefix + SAFETY_MS
    return ("allow" if predicted <= gap_budget_ms else "decode_deadline"), predicted


def summarize_opportunities(rows):
    result = {}
    for mode in ("active", "idle"):
        subset = [r for r in rows if bool(r["active_at_start"]) == (mode == "active")]
        fits = [r for r in subset if r["shape_fits"]]
        result[mode] = dict(prefill_iterations=len(subset),
                            two_admitted=sum(r["second_before"] is not None for r in subset),
                            shape_fits=len(fits),
                            fit_fraction=len(fits)/len(subset) if subset else 0.,
                            fresh_prefix_fits=sum(r["fresh_prefix_fit"] for r in fits),
                            deadline_feasible=sum(r["decision"] == "allow" for r in fits),
                            deadline_rejected=sum(r["decision"] == "decode_deadline" for r in fits))
    return result


def frequent(active):
    return (active["shape_fits"] >= MIN_OPPORTUNITIES and
            active["fit_fraction"] >= MIN_OPPORTUNITY_FRACTION)


def calibrate(pairs, repeats):
    """A/A band locked from paired medians, with bounded 5 ms / 1.5% rule."""
    result = {}
    complete = set(pairs) == {"burst", "pressure"}
    for family in ("burst", "pressure"):
        rows = pairs.get(family, [])
        complete &= len(rows) == repeats and all(r["a"]["exact"] and r["b"]["exact"] for r in rows)
        for key in METRICS:
            if key == "p95_worst_gap_ms" and family == "burst":
                continue
            name = f"{family}:{key}"
            values = [(r["a"]["metrics"].get(key), r["b"]["metrics"].get(key)) for r in rows]
            if not values or any(a is None or b is None or not isfinite(a) or not isfinite(b)
                                 for a,b in values):
                complete = False
                continue
            base = median((a+b)/2 for a,b in values)
            diff = abs(median(a-b for a,b in values))
            ratio = diff/max(base, 1e-9) if diff > FLOOR_MS else 0.
            result[name] = dict(median_baseline_ms=base, paired_median_abs_ms=diff,
                                p95_trial_abs_ms=percentile([abs(a-b) for a,b in values]),
                                empirical_ratio=ratio, locked_ratio=min(ratio, MAX_NOISE_RATIO),
                                stable=diff <= max(FLOOR_MS, MAX_NOISE_RATIO*base))
    return dict(complete=bool(complete), passed=bool(complete and len(result)==5 and
                all(r["stable"] for r in result.values())), metrics=result, floor_ms=FLOOR_MS,
                max_ratio=MAX_NOISE_RATIO, repeats=repeats)


def band(calibration, family, key, baseline):
    return max(FLOOR_MS, baseline*calibration["metrics"][f"{family}:{key}"]["locked_ratio"])


def branch_decision(active, promoted=False, correctness_failed=False, calibration_failed=False):
    if promoted:
        return "qualify-f42-on-f41"
    if calibration_failed:
        return "repeat-noisy-calibration"
    if not frequent(active):
        return "f43-adaptive-budget"
    if correctness_failed:
        return "f42-prefill-only-isolated-qualification"
    return "f42-prefill-only-packing"
