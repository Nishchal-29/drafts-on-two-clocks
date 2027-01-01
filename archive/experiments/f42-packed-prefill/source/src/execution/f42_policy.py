"""Pure prefill-only planning and strict, bounded F.4.2 probe gate."""
from dataclasses import dataclass
from math import isfinite
from statistics import median

from src.execution.f41_policy import TIE_TARGETS, STRESS_SEEDS

MAX_ROWS = 256
MAX_SEGMENTS = 3
ARMS = ("separate-original", "separate-selected", "packed-prefill")
PRIMARY = "burst-tail-triple"
MIN_GAIN_MS = 55.
MAX_PACKED_MS = 50.
S0_TARGET = (15, 11)  # pristine serial oracle; historical fast token was 323
TIMING_CASES = (PRIMARY, "burst-tail-pair", "ragged-16-64", "pressure-pair",
                "mixed-128-112", "pressure-cold-256")


@dataclass(frozen=True)
class PrefillSegment:
    slot: int
    old_length: int
    chunk: int
    prompt_length: int
    start: int
    end: int
    final: bool


def layout(entries, max_active, max_seq_len):
    """Entries are (owned slot, valid old length, chunk, total prompt length).

    Only exact requested chunks are accepted. No implicit truncation, padding,
    decode rows, duplicate slots, or graph-dummy position writes.
    """
    if not 2 <= len(entries) <= MAX_SEGMENTS:
        raise ValueError("Need two or three unfinished prefill segments")
    slots = set()
    rows = 0
    segments = []
    for slot, old, chunk, prompt in entries:
        if any(type(v) is not int for v in (slot, old, chunk, prompt)):
            raise ValueError("Segment coordinates must be integers")
        if slot in slots or not 0 <= slot < max_active:
            raise ValueError("Duplicate or invalid slot")
        if not 0 <= old < prompt or not 1 <= chunk <= prompt-old:
            raise ValueError("Invalid unfinished prompt or chunk")
        if prompt > max_seq_len-1 or old+chunk > max_seq_len-1:
            raise ValueError("Prompt exceeds usable KV capacity")
        end = rows+chunk
        if end > MAX_ROWS:
            raise ValueError("Packed physical rows exceed 256")
        segments.append(PrefillSegment(slot,old,chunk,prompt,rows,end,old+chunk==prompt))
        slots.add(slot)
        rows = end
    return tuple(segments), rows, tuple(s.end-1 for s in segments if s.final)


def prefix_snapshot(prompt_by_id, trace, before_step):
    """Logical trie snapshot of actually published complete 16-token blocks.

    Validated against each recorded first lookup. Used offline to corroborate
    real shape plans; the probe separately reconstructs real GPU KV copies.
    """
    published = set()
    def match(ids):
        n = 0
        for end in range(16, len(ids), 16):
            if tuple(ids[:end]) not in published:
                break
            n = end
        return n
    for row in trace:
        if row["step"] >= before_step:
            break
        a = row["first"]
        ids = prompt_by_id[a["request_id"]]
        if a["original_offset"] == 0 and match(ids) != a["prefix_hit"]:
            raise ValueError("Recorded prefix lookup differs from reconstructed snapshot")
        for end in range(16,a["old_length"]+a["chunk"]+1,16):
            published.add(tuple(ids[:end]))
    return {rid:match(ids) for rid,ids in prompt_by_id.items()}


def segment(rid, old, chunk):
    return dict(request_id=rid, old_length=old, chunk=chunk)


def timing_plans(inputs, audit):
    """Six fixed probes, with trace-backed cases explicitly distinguished."""
    prompts = {r["request_id"]:r["prompt_ids"] for rows in inputs.values() for r in rows}
    for family, step, ids, expected in (
            ("burst",17,("b8","b9","b10"),(112,240,496)),
            ("pressure",2,("s1","s2"),(16,16))):
        for trial in audit["audit"][family]:
            trace = trial["stats"]["f41_prefill_rows"]
            row = next(r for r in trace if r["step"] == step)
            hits = prefix_snapshot(prompts,trace,step)
            if tuple(hits[rid] for rid in ids) != expected or row["admitted_prefills"] < len(ids):
                raise ValueError("Trace-derived shape no longer matches the audit")
            if row["first"]["request_id"] != ids[0] or row["second_before"]["request_id"] != ids[1]:
                raise ValueError("Trace FIFO identities changed")
            # The third Burst row is corroborated by the next first/second pair.
            if len(ids)==3:
                nxt = next(r for r in trace if r["step"]==step+1)
                if nxt["first"]["request_id"]!=ids[1] or nxt["second_before"]["request_id"]!=ids[2]:
                    raise ValueError("Burst tail triple identities changed")
    return [
        dict(case_id=PRIMARY,source="burst",before_step=17,segments=[
            segment("b8",112,16),segment("b9",240,16),segment("b10",496,16)]),
        dict(case_id="burst-tail-pair",source="burst",before_step=17,segments=[
            segment("b8",112,16),segment("b9",240,16)]),
        dict(case_id="ragged-16-64",source="staged",segments=[
            segment("b8",112,16),segment("b4",64,64)]),
        dict(case_id="pressure-pair",source="pressure",before_step=2,segments=[
            segment("s1",16,112),segment("s2",16,112)]),
        # Explicit diagnostic chunk split; not a scheduler-native pair.
        dict(case_id="mixed-128-112",source="staged",segments=[
            segment("s0",0,128),segment("p0",0,112)]),
        # Both lookups on a cold snapshot. Sequential publication could give
        # s1 a 16-token hit, but that is NOT assumed for this packed group.
        dict(case_id="pressure-cold-256",source="cold",segments=[
            segment("s0",0,128),segment("s1",0,128)],donor_recipient="b2"),
    ]


def numeric_plans(by_id):
    """One actual packed trajectory per distinct mined request; full budgets."""
    plans = [
        dict(case_id="s0-staged-240",source="staged",segments=[
            segment("s0",0,128),segment("s1",16,112)]),
        dict(case_id="consecutive-128",source="staged",rounds=2,segments=[
            segment("b1",0,128),segment("b2",0,128)]),
        dict(case_id="all-intermediate",source="staged",segments=[
            segment("b5",128,64),segment("b7",128,64)]),
    ]
    for seed in STRESS_SEEDS:
        seen=set()
        for rid,off,token in TIE_TARGETS[seed]:
            if rid in seen:
                continue
            seen.add(rid)
            target=f"{seed}:{rid}"
            row=by_id[target]
            n=len(row["prompt_ids"])
            old=(n-1)//128*128
            targets=[dict(request_id=target,offset=o,expected=t)
                     for r,o,t in TIE_TARGETS[seed] if r==rid]
            plans.append(dict(case_id=f"tie-{target}",source="staged",seed=seed,
                              targets=targets,segments=[segment(target,old,n-old),
                                                        segment("b0",0,128)]))
    return plans


def summarize(report):
    """Fail closed on missing arms, incomplete trials, target coverage or drift."""
    timing=report.get("timing",[])
    numeric=report.get("numerical",[])
    settings=report.get("settings",{})
    numeric_ids=settings.get("numerical_case_ids",[])
    repeats=settings.get("repeats",0)
    timing_complete=(len(timing)==len(TIMING_CASES) and
                     {x["case_id"] for x in timing}==set(TIMING_CASES) and repeats>=5)
    def timing_ok(row):
        if set(row.get("arms",{}))!=set(ARMS):
            return False
        breakdown=row.get("breakdown",{})
        if (set(breakdown)!={"projections_mlp","segment_sdpa_kv","lm_head_gather"} or
            not all(isfinite(b["cuda_ms"]) and b["cuda_ms"]>=0 and b["event_pairs"]>0
                    for b in breakdown.values()) or not 1<=row.get("physical_rows",0)<=MAX_ROWS):
            return False
        return all(len(row["arms"][arm].get("wall_ms",[]))==repeats and
                   all(isfinite(x) and x>0 for x in row["arms"][arm]["wall_ms"]) and
                   len(row["arms"][arm].get("predictions",[]))==repeats
                   for arm in ARMS)
    timing_complete &= all(timing_ok(r) for r in timing)
    numeric_complete=(bool(numeric_ids) and len(numeric)==len(numeric_ids) and
                      {r["case_id"] for r in numeric}==set(numeric_ids) and
                      all(set(r.get("arms",{}))==set(ARMS) for r in numeric))
    keys={(f"{seed}:{rid}",off,token) for seed,targets in TIE_TARGETS.items()
          for rid,off,token in targets}
    covered=set()
    s0_cases=set()
    for row in numeric:
        for t in row.get("targets",[]):
            if t.get("oracle_exact") and t.get("all_arms_exact") and t.get("packed_exposed"):
                covered.add((t["request_id"],t["offset"],t["expected"]))
                if t["request_id"]=="s0" and (t["offset"],t["expected"])==S0_TARGET:
                    s0_cases.add(row["case_id"])
    exact=bool(numeric_complete and all(
        a.get("exact") and a.get("valid_prefix_unchanged") and a.get("finite_kv") and
        a.get("ownership_ok") and a.get("actual_packed_rounds")==(
            row.get("rounds",1) if arm=="packed-prefill" else 0)
        for row in numeric for arm,a in row["arms"].items()))
    numerical_by_id={r["case_id"]:r for r in numeric}
    timed_parity=bool(timing_complete and numeric_complete and set(TIMING_CASES)<=set(numerical_by_id) and all(
        all(row["arms"][arm].get("repeat_predictions_agree") is True and
            row["arms"][arm]["predictions"][0]==
            numerical_by_id[row["case_id"]]["arms"][arm]["first_tokens"][0]
            for arm in ARMS)
        and all(row["arms"][arm]["predictions"][0]==row["arms"][ARMS[0]]["predictions"][0]
                for arm in ARMS) for row in timing))
    target_ok=(keys<=covered and {"mixed-128-112","pressure-cold-256","s0-staged-240"}<=s0_cases)
    triple=next((r for r in timing if r["case_id"]==PRIMARY),{})
    gain=packed=None
    if timing_complete:
        arms=triple["arms"]
        gain=median(a-b for a,b in zip(arms["separate-original"]["wall_ms"],
                                     arms["packed-prefill"]["wall_ms"],strict=True))
        packed=median(arms["packed-prefill"]["wall_ms"])
    speed=bool(gain is not None and gain>=MIN_GAIN_MS and packed<=MAX_PACKED_MS and
               triple.get("physical_rows")==48 and
               [(s["old_length"],s["chunk"]) for s in triple["plan"]["segments"]]==
               [(112,16),(240,16),(496,16)] and triple["plan"]["source"]=="burst")
    complete=bool(timing_complete and numeric_complete and report.get("pinned_canary_exact") and
                  report.get("discarded_warmup_complete"))
    idle_bonus=next((r.get("idle_start_separate_bonus") for r in numeric
                     if r["case_id"]=="pressure-cold-256"),None)
    idle_bonus_ok=bool(idle_bonus and idle_bonus.get("exact") and
                       idle_bonus.get("prefix_hits")=={"s0":0,"s1":16})
    ready=bool(complete and exact and timed_parity and target_ok and speed and idle_bonus_ok)
    return dict(complete=complete,timing_complete=bool(timing_complete),
                numerical_complete=bool(numeric_complete),all_exact=exact,
                timed_prediction_parity=timed_parity,
                idle_start_separate_exact=idle_bonus_ok,
                mined_offsets_covered=len(keys&covered),mined_offsets_required=len(keys),
                s0_cases_covered=sorted(s0_cases),tie_coverage=target_ok,
                triple_gain_ms=gain,triple_packed_ms=packed,
                min_gain_ms=MIN_GAIN_MS,max_packed_ms=MAX_PACKED_MS,speed_gate=speed,
                ready_for_scheduler_pilot=ready,scheduler_authorized=False,
                decision=("f42.2-scheduler-pilot" if ready else
                          "f43-adaptive-budget" if complete else "blocked-incomplete"))
